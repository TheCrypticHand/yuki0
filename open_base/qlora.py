"""4-bit QLoRA fine-tuning for an RTX 2080 Super and other CUDA GPUs.

Defaults for a Turing 8 GB card, aimed at Qwen2.5-3B-Instruct:

- NF4, double quantization, FP16 compute (never BF16 on this profile)
- ``paged_adamw_8bit``
- gradient checkpointing
- batch size 1, gradient accumulation 16, sequence length 512

1.5B models get a longer sequence. 7B models get a shorter sequence, a higher
accumulation count, rank 8, and attention-only adapters. Ampere and newer GPUs
select BF16 automatically unless ``--profile rtx_2080_super`` pins FP16.

``transformers``, ``peft``, and ``bitsandbytes`` are imported only when training
starts, so ``--help`` and the unit tests do not need them.
"""

from __future__ import annotations

import argparse
import contextlib
import random
import time
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from lmkit.cli import configure_stdio
from lmkit.files import ensure_empty_or_overwrite, save_json
from lmkit.hardware import DEVICES, PRECISIONS, PROFILES, detect_hardware
from lmkit.schedule import cosine_warmup_lr
from open_base.abliterate import find_token_embedding
from open_base.config import QLoRAConfig, ResolvedQLoRA, resolve_qlora
from open_base.dataset import load_records, prepare_sft_rows, render_chatml


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _scaler(enabled: bool) -> torch.amp.GradScaler:
    if not enabled:
        return torch.amp.GradScaler(enabled=False)
    return torch.amp.GradScaler("cuda", enabled=True)


def _autocast(resolved: ResolvedQLoRA, device_type: str) -> contextlib.AbstractContextManager[None]:
    if resolved.bf16:
        return torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16)
    if resolved.fp16 and device_type in {"cuda", "mps"}:
        return torch.amp.autocast(device_type=device_type, dtype=torch.float16)
    return contextlib.nullcontext()


def _input_device(model: torch.nn.Module) -> torch.device:
    embedding = find_token_embedding(model)
    if embedding is not None:
        return embedding.weight.device
    return next(model.parameters()).device


def _enable_checkpointing(model: torch.nn.Module) -> None:
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()


def _encode_with_tokenizer(tokenizer: Any, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    encoded = None
    try:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    except (TypeError, ValueError):
        encoded = None
    if encoded is not None and "offset_mapping" in getattr(encoded, "keys", lambda: encoded)():
        ids = [int(token) for token in encoded["input_ids"]]
        offsets = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
        return ids, offsets
    ids = [int(token) for token in tokenizer.encode(text, add_special_tokens=False)]
    if len(ids) == len(text):
        return ids, [(index, index + 1) for index in range(len(text))]
    raise RuntimeError(
        "The tokenizer did not return offset mappings. Load a fast tokenizer "
        "(AutoTokenizer defaults to one for Qwen, LLaMA, and Mistral)."
    )


class _RowDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, rows: list[dict[str, list[int]]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        return {
            "input_ids": torch.tensor(row["input_ids"], dtype=torch.long),
            "labels": torch.tensor(row["labels"], dtype=torch.long),
            "attention_mask": torch.tensor(row["attention_mask"], dtype=torch.long),
        }


def _collate(features: list[dict[str, torch.Tensor]], pad_id: int) -> dict[str, torch.Tensor]:
    width = max(int(feature["input_ids"].shape[0]) for feature in features)
    input_ids = []
    labels = []
    attention = []
    for feature in features:
        length = int(feature["input_ids"].shape[0])
        pad = width - length
        input_ids.append(
            torch.cat((feature["input_ids"], torch.full((pad,), pad_id, dtype=torch.long)))
            if pad
            else feature["input_ids"]
        )
        labels.append(
            torch.cat((feature["labels"], torch.full((pad,), -100, dtype=torch.long))) if pad else feature["labels"]
        )
        attention.append(
            torch.cat((feature["attention_mask"], torch.zeros(pad, dtype=torch.long)))
            if pad
            else feature["attention_mask"]
        )
    return {
        "input_ids": torch.stack(input_ids),
        "labels": torch.stack(labels),
        "attention_mask": torch.stack(attention),
    }


def _load_model(cfg: QLoRAConfig, resolved: ResolvedQLoRA) -> tuple[Any, Any]:
    try:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise SystemExit(
            "QLoRA needs transformers, peft, and accelerate. "
            "NF4 also needs bitsandbytes. Install them with: pip install -r requirements.txt"
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model_name,
        trust_remote_code=cfg.trust_remote_code,
        local_files_only=cfg.local_files_only,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    compute_dtype = torch.bfloat16 if resolved.bf16 else torch.float16
    if resolved.load_in_4bit:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError as exc:
            raise SystemExit(
                "4-bit NF4 QLoRA requires bitsandbytes with a CUDA build. "
                "On Windows or Linux, install a CUDA PyTorch first, then: pip install bitsandbytes"
            ) from exc
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_name,
            quantization_config=quant,
            device_map="auto",
            trust_remote_code=cfg.trust_remote_code,
            local_files_only=cfg.local_files_only,
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=resolved.grad_checkpoint)
    else:
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[resolved.precision]
        device_map = "auto" if torch.cuda.is_available() or getattr(torch.backends, "mps", None) else None
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_name,
            torch_dtype=dtype,
            device_map=device_map,
            low_cpu_mem_usage=True,
            trust_remote_code=cfg.trust_remote_code,
            local_files_only=cfg.local_files_only,
        )
    if getattr(model, "config", None) is not None:
        model.config.use_cache = False
    adapter = LoraConfig(
        r=resolved.lora_r,
        lora_alpha=resolved.lora_alpha,
        lora_dropout=resolved.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(resolved.target_modules),
    )
    model = get_peft_model(model, adapter)
    if getattr(model, "config", None) is not None:
        model.config.use_cache = False
    if resolved.grad_checkpoint:
        _enable_checkpointing(model)
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()
    return tokenizer, model


def _make_optimizer(model: torch.nn.Module, resolved: ResolvedQLoRA) -> torch.optim.Optimizer:
    params = [param for param in model.parameters() if param.requires_grad]
    if not params:
        raise RuntimeError("LoRA added no trainable parameters. Check --target-modules against this architecture.")
    if resolved.optim == "paged_adamw_8bit":
        import bitsandbytes as bnb

        return bnb.optim.PagedAdamW8bit(params, lr=resolved.lr)
    return torch.optim.AdamW(params, lr=resolved.lr)


def _save_adapter(model: Any, tokenizer: Any, output: Path, resolved: ResolvedQLoRA, step: int) -> None:
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    save_json(
        output / "run.json",
        {
            "model_name": resolved.model_name,
            "load_in_4bit": resolved.load_in_4bit,
            "precision": resolved.precision,
            "fp16": resolved.fp16,
            "bf16": resolved.bf16,
            "optim": resolved.optim,
            "lora_r": resolved.lora_r,
            "lora_alpha": resolved.lora_alpha,
            "target_modules": list(resolved.target_modules),
            "seq_len": resolved.seq_len,
            "completed_steps": step,
            "size_bucket": resolved.size_bucket,
            "memory_bucket": resolved.memory_bucket,
        },
    )


def run_qlora(cfg: QLoRAConfig) -> Path:
    hardware = detect_hardware(
        device=cfg.device,
        precision=cfg.precision,
        profile=cfg.profile,
        vram_gb=cfg.vram_gb,
        ram_gb=cfg.ram_gb,
        cuda_index=cfg.cuda_index,
    )
    resolved = resolve_qlora(cfg, hardware)
    print(hardware.format_report(), flush=True)
    print(
        f"QLoRA {resolved.model_name} size={resolved.size_bucket} bucket={resolved.memory_bucket} "
        f"4bit={resolved.load_in_4bit} precision={resolved.precision} seq={resolved.seq_len} "
        f"batch={resolved.batch_size} accum={resolved.grad_accum} lr={resolved.lr:g} "
        f"r={resolved.lora_r} optim={resolved.optim}",
        flush=True,
    )
    for note in resolved.notes:
        print(f"- {note}", flush=True)

    ensure_empty_or_overwrite(Path(cfg.output), cfg.overwrite)
    _set_seed(cfg.seed)
    tokenizer, model = _load_model(cfg, resolved)
    records = load_records(Path(cfg.data))

    def render(messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
        apply = getattr(tokenizer, "apply_chat_template", None)
        if apply is not None:
            try:
                return str(apply(list(messages), tokenize=False, add_generation_prompt=add_generation_prompt))
            except Exception:
                pass
        return render_chatml(messages, add_generation_prompt=add_generation_prompt)

    rows = prepare_sft_rows(
        records,
        lambda text: _encode_with_tokenizer(tokenizer, text),
        resolved.seq_len,
        render=render,
    )
    if len(rows) < resolved.batch_size:
        raise SystemExit(
            f"Only {len(rows)} trainable row(s) for batch size {resolved.batch_size}. "
            "Add data or lower --batch-size."
        )
    pad_id = int(tokenizer.pad_token_id)
    loader = DataLoader(
        _RowDataset(rows),
        batch_size=resolved.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=cfg.num_workers,
        collate_fn=partial(_collate, pad_id=pad_id),
    )
    updates_per_epoch = max(1, len(loader) // resolved.grad_accum)
    if resolved.max_steps > 0:
        total_updates = resolved.max_steps
    else:
        total_updates = max(1, int(round(resolved.epochs * updates_per_epoch)))
    warmup_steps = int(round(total_updates * resolved.warmup_ratio))
    print(
        f"{len(rows)} rows, {total_updates} optimizer steps, warmup {warmup_steps}.",
        flush=True,
    )

    optimizer = _make_optimizer(model, resolved)
    scaler = _scaler(hardware.use_grad_scaler and resolved.fp16 and not resolved.bf16)
    device = _input_device(model)
    model.train()

    def batches():
        while True:
            for batch in loader:
                yield batch

    stream = batches()
    model.zero_grad(set_to_none=True)
    for step in range(total_updates):
        lr = cosine_warmup_lr(step, total_updates, warmup_steps, resolved.lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        started = time.perf_counter()
        for _micro in range(resolved.grad_accum):
            batch = next(stream)
            batch = {key: value.to(device) for key, value in batch.items()}
            with _autocast(resolved, hardware.device_type):
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                    use_cache=False,
                )
                if outputs.loss is None:
                    raise RuntimeError("The model did not return a loss. Check that labels were passed through.")
                loss = outputs.loss / resolved.grad_accum
            scaler.scale(loss).backward()
            step_loss += float(loss.detach().float().cpu())
        if resolved.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [param for param in model.parameters() if param.requires_grad],
                resolved.grad_clip,
            )
        scaler.step(optimizer)
        scaler.update()
        completed = step + 1
        if not torch.isfinite(torch.tensor(step_loss)):
            raise RuntimeError("Loss is not finite. Lower --lr or shorten --seq-len.")
        if completed == 1 or completed % resolved.logging_steps == 0 or completed == total_updates:
            elapsed = max(time.perf_counter() - started, 1e-9)
            tokens = resolved.batch_size * resolved.seq_len * resolved.grad_accum
            print(
                f"step {completed}/{total_updates} loss {step_loss:.4f} lr {lr:.6g} "
                f"({tokens / elapsed:.0f} tok/s)",
                flush=True,
            )
        if completed % resolved.save_every == 0 or completed == total_updates:
            _save_adapter(model, tokenizer, Path(cfg.output), resolved, completed)
            print(f"Saved adapter to {cfg.output}", flush=True)
    return Path(cfg.output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NF4 QLoRA fine-tune an open-weight chat model.")
    parser.add_argument("--model", required=True, help="Hugging Face id or a local directory (for example an abliterated save).")
    parser.add_argument("--data", type=Path, required=True, help="JSONL or JSON chat / instruction file, or a directory of them.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=PROFILES, default="auto")
    parser.add_argument("--device", choices=DEVICES, default=None)
    parser.add_argument("--precision", choices=PRECISIONS, default="auto")
    parser.add_argument("--4bit", action=argparse.BooleanOptionalAction, default=None, dest="load_in_4bit")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--lora-r", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", default=None, help="Comma-separated module names. Default matches the model size.")
    parser.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--optim", choices=("auto", "paged_adamw_8bit", "adamw_torch"), default=None)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cuda-index", type=int, default=None)
    parser.add_argument("--vram-gb", type=float, default=None)
    parser.add_argument("--ram-gb", type=float, default=None)
    return parser


def config_from_args(args: argparse.Namespace) -> QLoRAConfig:
    modules = None
    if args.target_modules:
        modules = tuple(part.strip() for part in args.target_modules.split(",") if part.strip())
        if not modules:
            raise SystemExit("--target-modules did not contain any names")
    optim = None if args.optim in {None, "auto"} else args.optim
    return QLoRAConfig(
        model_name=args.model,
        data=Path(args.data).expanduser(),
        output=Path(args.output).expanduser(),
        profile=args.profile,
        precision=args.precision,
        device=args.device,
        load_in_4bit=args.load_in_4bit,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        seq_len=args.seq_len,
        lr=args.lr,
        epochs=args.epochs,
        max_steps=args.max_steps,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=modules,
        grad_checkpoint=args.grad_checkpoint,
        optim=optim,
        warmup_ratio=args.warmup_ratio,
        save_every=args.save_every,
        logging_steps=args.logging_steps,
        seed=args.seed,
        overwrite=args.overwrite,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
        grad_clip=args.grad_clip,
        num_workers=args.num_workers,
        cuda_index=args.cuda_index,
        vram_gb=args.vram_gb,
        ram_gb=args.ram_gb,
    )


def main(argv: list[str] | None = None) -> None:
    configure_stdio()
    args = build_parser().parse_args(argv)
    try:
        output = run_qlora(config_from_args(args))
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Adapter: {output}", flush=True)


if __name__ == "__main__":
    main()
