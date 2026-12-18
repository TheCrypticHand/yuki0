"""Pretrain or supervised-finetune the from-scratch transformer.

Examples, from the repository root:

    python -m from_scratch.train --preset tiny --data examples/tiny_corpus.txt --output runs/tiny --steps 200 --profile rtx_2080_super
    python -m from_scratch.train --mode sft --preset tiny --data examples/sft_sample.jsonl --output runs/tiny-sft --steps 100 --profile rtx_2080_super

FP16 mixed precision (``torch.amp`` autocast + ``GradScaler``) is used on CUDA
when the selected precision is FP16. That is the RTX 2080 Super path. BF16 is
selected only for compute capability 8.0 or newer. CPU and a missing GPU fall
back to FP32. Batch size, sequence length, and gradient checkpointing default
from the preset and the detected VRAM.
"""

from __future__ import annotations

import argparse
import contextlib
import random
import time
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from from_scratch.checkpoint import (
    load_model_weights,
    load_torch_checkpoint,
    model_config_from_dict,
    resolve_checkpoint,
    restore_rng,
    save_checkpoint,
    write_latest,
    write_run_metadata,
)
from from_scratch.config import (
    ModelConfig,
    TrainDefaults,
    build_model_config,
    preset_names,
    resolve_train_defaults,
)
from from_scratch.data import (
    CausalDataset,
    build_pretrain_rows,
    build_sft_rows,
    collate_batch,
    encode_pretrain,
    list_corpus_files,
    load_records,
    record_to_text,
)
from from_scratch.model import TransformerLM
from from_scratch.tokenizer import DEFAULT_SPECIALS, ByteLevelBPETokenizer
from lmkit.cli import configure_stdio
from lmkit.files import ensure_empty_or_overwrite
from lmkit.hardware import DEVICES, PRECISIONS, PROFILES, HardwareInfo, detect_hardware, memory_bucket
from lmkit.schedule import cosine_warmup_lr


@dataclass
class TrainConfig:
    mode: str
    preset: str
    data: Path
    output: Path
    tokenizer: Path | None
    vocab_size: int | None
    steps: int
    batch_size: int | None
    grad_accum: int | None
    seq_len: int | None
    lr: float | None
    warmup_steps: int | None
    weight_decay: float
    grad_checkpoint: bool | None
    precision: str
    profile: str
    device: str | None
    seed: int
    save_every: int
    resume: Path | None
    overwrite: bool
    tokenizer_max_bytes: int
    max_train_tokens: int | None
    num_workers: int
    grad_clip: float
    min_lr_ratio: float
    dropout: float
    log_every: int
    shuffle: bool
    cuda_index: int | None
    vram_gb: float | None
    ram_gb: float | None
    model_config: ModelConfig | None = None


@dataclass
class TrainResult:
    losses: list[float]
    output_dir: Path
    completed_steps: int
    checkpoint: Path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_scaler(enabled: bool) -> torch.amp.GradScaler:
    if not enabled:
        return torch.amp.GradScaler(enabled=False)
    return torch.amp.GradScaler("cuda", enabled=True)


def autocast_context(hardware: HardwareInfo) -> contextlib.AbstractContextManager[None]:
    if hardware.precision == "fp32" or hardware.device_type == "cpu":
        return contextlib.nullcontext()
    dtype = torch.float16 if hardware.precision == "fp16" else torch.bfloat16
    return torch.amp.autocast(device_type=hardware.device_type, dtype=dtype)


def _cycle(loader: DataLoader) -> object:
    while True:
        yielded = False
        for batch in loader:
            yielded = True
            yield batch
        if not yielded:
            raise RuntimeError("The DataLoader produced no batches. Lower --batch-size or add data.")


def _decay_groups(model: TransformerLM, weight_decay: float) -> list[dict[str, object]]:
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith(".bias"):
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def _set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def _tokenizer_texts(records: list[dict[str, object]], max_bytes: int) -> list[str]:
    texts: list[str] = []
    used = 0
    for record in records:
        text = record_to_text(record)
        texts.append(text)
        used += len(text.encode("utf-8"))
        if used >= max_bytes:
            break
    return texts


def _load_or_train_tokenizer(cfg: TrainConfig, records: list[dict[str, object]], target_vocab: int) -> ByteLevelBPETokenizer:
    if cfg.tokenizer is not None and Path(cfg.tokenizer).is_file():
        tokenizer = ByteLevelBPETokenizer.load(cfg.tokenizer)
        if cfg.vocab_size is not None and tokenizer.vocab_size != cfg.vocab_size:
            print(
                f"Loaded tokenizer vocab is {tokenizer.vocab_size}, "
                f"which differs from --vocab-size {cfg.vocab_size}. Using {tokenizer.vocab_size}.",
                flush=True,
            )
        return tokenizer
    print(f"Training byte-level BPE tokenizer toward vocab {target_vocab}.", flush=True)
    tokenizer = ByteLevelBPETokenizer(DEFAULT_SPECIALS)
    tokenizer.train(
        _tokenizer_texts(records, cfg.tokenizer_max_bytes),
        vocab_size=target_vocab,
        min_frequency=2,
        show_progress=True,
    )
    if tokenizer.vocab_size < target_vocab:
        print(
            f"Tokenizer stopped at vocab {tokenizer.vocab_size} "
            f"(the corpus did not have enough repeated pairs to reach {target_vocab}).",
            flush=True,
        )
    return tokenizer


def _cap_tokens(token_ids: list[int], limit: int | None) -> list[int]:
    if limit is None or len(token_ids) <= limit:
        return token_ids
    print(f"Capping training tokens at {limit} (--max-train-tokens).", flush=True)
    return token_ids[:limit]


def run_training(cfg: TrainConfig) -> TrainResult:
    if cfg.mode not in {"pretrain", "sft"}:
        raise SystemExit("--mode must be pretrain or sft")
    if cfg.steps < 1:
        raise SystemExit("--steps must be >= 1")
    if cfg.grad_clip < 0:
        raise SystemExit("--grad-clip must be >= 0")
    if cfg.num_workers < 0:
        raise SystemExit("--num-workers must be >= 0")
    if cfg.dropout < 0 or cfg.dropout >= 1:
        raise SystemExit("--dropout must be in [0, 1)")

    set_seed(cfg.seed)
    hardware = detect_hardware(
        device=cfg.device,
        precision=cfg.precision,
        profile=cfg.profile,
        vram_gb=cfg.vram_gb,
        ram_gb=cfg.ram_gb,
        cuda_index=cfg.cuda_index,
    )
    defaults: TrainDefaults = resolve_train_defaults(cfg.preset, hardware)
    batch_size = cfg.batch_size if cfg.batch_size is not None else defaults.batch_size
    grad_accum = cfg.grad_accum if cfg.grad_accum is not None else defaults.grad_accum
    seq_len = cfg.seq_len if cfg.seq_len is not None else defaults.seq_len
    lr = cfg.lr if cfg.lr is not None else defaults.lr
    grad_checkpoint = defaults.grad_checkpoint if cfg.grad_checkpoint is None else cfg.grad_checkpoint
    warmup_steps = cfg.warmup_steps
    if warmup_steps is None:
        warmup_steps = int(round(cfg.steps * defaults.warmup_ratio))
    if batch_size < 1 or grad_accum < 1 or seq_len < 2:
        raise SystemExit("batch size and grad accum must be >= 1, and seq len must be >= 2")
    if warmup_steps < 0 or warmup_steps > cfg.steps:
        raise SystemExit("--warmup-steps must be between 0 and --steps")

    print(hardware.format_report(), flush=True)
    bucket = memory_bucket(hardware.vram_gb, hardware.device_type, hardware.profile)
    print(
        f"Train {cfg.mode} preset={cfg.preset} bucket={bucket} "
        f"batch={batch_size} accum={grad_accum} seq={seq_len} lr={lr:g} "
        f"checkpointing={grad_checkpoint}",
        flush=True,
    )
    if bucket == "8gb" and cfg.preset == "medium":
        print(
            "Medium on an 8 GB budget uses batch 1 and gradient checkpointing. "
            "Lower --seq-len if the allocator runs out of memory.",
            flush=True,
        )

    if cfg.resume is None:
        ensure_empty_or_overwrite(cfg.output, cfg.overwrite)
    else:
        cfg.output.mkdir(parents=True, exist_ok=True)

    records = load_records(cfg.data)
    target_vocab = cfg.vocab_size
    if target_vocab is None:
        from from_scratch.config import PRESETS

        target_vocab = PRESETS[cfg.preset].vocab_size

    resume_payload = None
    resume_path = None
    if cfg.resume is not None:
        resume_path = resolve_checkpoint(cfg.resume)
        resume_payload = load_torch_checkpoint(resume_path)
        if cfg.tokenizer is None:
            sibling = resume_path.parent / "tokenizer.json"
            if sibling.is_file():
                cfg.tokenizer = sibling

    tokenizer = _load_or_train_tokenizer(cfg, records, target_vocab)
    tokenizer.save(cfg.output / "tokenizer.json")

    if resume_payload is not None:
        saved_config = model_config_from_dict(resume_payload["model_config"])
        if saved_config.vocab_size != tokenizer.vocab_size:
            raise SystemExit(
                f"Checkpoint vocab {saved_config.vocab_size} does not match tokenizer vocab {tokenizer.vocab_size}."
            )
        model = TransformerLM(saved_config)
        load_model_weights(model, resume_payload["model"])
        start_step = int(resume_payload["step"])
        print(f"Resumed {resume_path} at step {start_step}.", flush=True)
    else:
        if cfg.model_config is not None:
            fresh_config = cfg.model_config
        else:
            fresh_config = build_model_config(
                cfg.preset,
                vocab_size=tokenizer.vocab_size,
                max_seq_len=seq_len,
                dropout=cfg.dropout,
                pad_id=tokenizer.pad_id,
            )
        model = TransformerLM(
            replace(
                fresh_config,
                vocab_size=tokenizer.vocab_size,
                max_seq_len=seq_len,
                dropout=cfg.dropout,
                pad_id=tokenizer.pad_id,
            )
        )
        start_step = 0

    if start_step >= cfg.steps:
        final_name = f"checkpoint-{start_step:08d}.pt"
        print(f"Checkpoint is already at step {start_step}, which meets --steps {cfg.steps}.", flush=True)
        return TrainResult([], cfg.output, start_step, cfg.output / final_name)

    model.set_gradient_checkpointing(grad_checkpoint)
    model.to(hardware.device)
    model.tie_weights()
    print(f"Parameters: {model.num_parameters():,}", flush=True)

    if cfg.mode == "pretrain":
        token_ids = _cap_tokens(encode_pretrain(tokenizer, records), cfg.max_train_tokens)
        rows = build_pretrain_rows(token_ids, seq_len)
    else:
        rows = build_sft_rows(tokenizer, records, seq_len)
    if len(rows) < batch_size:
        raise SystemExit(
            f"The dataset has {len(rows)} sequence(s) but the batch size is {batch_size}. "
            "Add data, lower --seq-len, or lower --batch-size."
        )
    generator = torch.Generator()
    generator.manual_seed(cfg.seed)
    loader = DataLoader(
        CausalDataset(rows),
        batch_size=batch_size,
        shuffle=cfg.shuffle,
        drop_last=True,
        num_workers=cfg.num_workers,
        generator=generator,
        pin_memory=hardware.device_type == "cuda",
        collate_fn=partial(collate_batch, pad_id=tokenizer.pad_id),
    )
    batches = _cycle(loader)

    optimizer = torch.optim.AdamW(_decay_groups(model, cfg.weight_decay), lr=lr, betas=(0.9, 0.95))
    scaler = make_scaler(hardware.use_grad_scaler)
    if resume_payload is not None:
        optimizer.load_state_dict(resume_payload["optimizer"])
        scaler_state = resume_payload.get("scaler") or {}
        if scaler_state:
            try:
                scaler.load_state_dict(scaler_state)
            except Exception as exc:
                print(f"Skipping GradScaler restore ({exc}).", flush=True)
        restore_rng(resume_payload.get("rng"))

    write_run_metadata(
        cfg.output,
        model.config,
        cfg.preset,
        {
            "mode": cfg.mode,
            "precision": hardware.precision,
            "profile": hardware.profile,
            "device": str(hardware.device),
            "seq_len": seq_len,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
        },
    )

    pin = hardware.device_type == "cuda"
    losses: list[float] = []
    model.train()
    completed = start_step
    for step in range(start_step, cfg.steps):
        step_lr = cosine_warmup_lr(step, cfg.steps, warmup_steps, lr, cfg.min_lr_ratio)
        _set_lr(optimizer, step_lr)
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        started = time.perf_counter()
        for _micro in range(grad_accum):
            batch = next(batches)
            input_ids = batch["input_ids"].to(hardware.device, non_blocking=pin)
            labels = batch["labels"].to(hardware.device, non_blocking=pin)
            attention_mask = batch["attention_mask"].to(hardware.device, non_blocking=pin)
            with autocast_context(hardware):
                logits, _caches = model(
                    input_ids[:, :-1],
                    attention_mask=attention_mask[:, :-1],
                    use_cache=False,
                )
                raw = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)).float(),
                    labels[:, 1:].reshape(-1),
                    ignore_index=-100,
                )
                loss = raw / grad_accum
            scaler.scale(loss).backward()
            step_loss += float(loss.detach().float().cpu())
        if cfg.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        completed = step + 1
        losses.append(step_loss)
        if not torch.isfinite(torch.tensor(step_loss)):
            raise RuntimeError(
                "Loss is not finite. Lower --lr, or check that SFT examples still contain assistant tokens."
            )
        elapsed = max(time.perf_counter() - started, 1e-9)
        should_log = completed == start_step + 1 or completed % cfg.log_every == 0 or completed == cfg.steps
        if should_log:
            tokens = batch_size * seq_len * grad_accum
            print(
                f"step {completed}/{cfg.steps} loss {step_loss:.4f} lr {step_lr:.6g} "
                f"({tokens / elapsed:.0f} tok/s)",
                flush=True,
            )
        if cfg.save_every > 0 and completed % cfg.save_every == 0:
            _save(cfg, model, optimizer, scaler, completed, step_loss, hardware, seq_len, batch_size, grad_accum, lr)

    final_loss = losses[-1] if losses else None
    checkpoint = _save(
        cfg, model, optimizer, scaler, completed, final_loss, hardware, seq_len, batch_size, grad_accum, lr
    )
    return TrainResult(losses, cfg.output, completed, checkpoint)


def _save(
    cfg: TrainConfig,
    model: TransformerLM,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    step: int,
    loss: float | None,
    hardware: HardwareInfo,
    seq_len: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
) -> Path:
    name = f"checkpoint-{step:08d}.pt"
    path = cfg.output / name
    save_checkpoint(
        path,
        model,
        optimizer,
        scaler,
        step,
        {
            "mode": cfg.mode,
            "preset": cfg.preset,
            "data": str(cfg.data),
            "seq_len": seq_len,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "lr": lr,
            "precision": hardware.precision,
            "profile": hardware.profile,
            "device": str(hardware.device),
        },
        loss,
    )
    write_latest(cfg.output, name, step)
    print(f"Saved {path}", flush=True)
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pretrain or SFT the from-scratch transformer.")
    parser.add_argument("--mode", choices=("pretrain", "sft"), default="pretrain")
    parser.add_argument("--preset", choices=preset_names(), default="tiny")
    parser.add_argument("--data", type=Path, required=True, help="A .txt/.jsonl/.json file or a directory of them.")
    parser.add_argument("--output", type=Path, required=True, help="Run directory for the tokenizer and checkpoints.")
    parser.add_argument("--tokenizer", type=Path, default=None, help="Existing tokenizer.json. Trained from --data if omitted.")
    parser.add_argument("--vocab-size", type=int, default=None, help="Tokenizer target size. Defaults to the preset.")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--precision", choices=PRECISIONS, default="auto")
    parser.add_argument("--profile", choices=PROFILES, default="auto")
    parser.add_argument("--device", choices=DEVICES, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=100, help="Checkpoint interval in optimizer steps. 0 saves only at the end.")
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint file or run directory.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--tokenizer-max-bytes", type=int, default=5_000_000)
    parser.add_argument("--max-train-tokens", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--shuffle", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cuda-index", type=int, default=None)
    parser.add_argument("--vram-gb", type=float, default=None)
    parser.add_argument("--ram-gb", type=float, default=None)
    return parser


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    return TrainConfig(
        mode=args.mode,
        preset=args.preset,
        data=Path(args.data).expanduser(),
        output=Path(args.output).expanduser(),
        tokenizer=Path(args.tokenizer).expanduser() if args.tokenizer else None,
        vocab_size=args.vocab_size,
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        seq_len=args.seq_len,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_checkpoint=args.grad_checkpoint,
        precision=args.precision,
        profile=args.profile,
        device=args.device,
        seed=args.seed,
        save_every=args.save_every,
        resume=Path(args.resume).expanduser() if args.resume else None,
        overwrite=args.overwrite,
        tokenizer_max_bytes=args.tokenizer_max_bytes,
        max_train_tokens=args.max_train_tokens,
        num_workers=args.num_workers,
        grad_clip=args.grad_clip,
        min_lr_ratio=args.min_lr_ratio,
        dropout=args.dropout,
        log_every=max(1, args.log_every),
        shuffle=args.shuffle,
        cuda_index=args.cuda_index,
        vram_gb=args.vram_gb,
        ram_gb=args.ram_gb,
    )


def main(argv: list[str] | None = None) -> None:
    configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    # Touch the file list early so a bad path fails before any training work.
    try:
        list_corpus_files(Path(args.data).expanduser())
        result = run_training(config_from_args(args))
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    if result.losses:
        print(f"Final loss {result.losses[-1]:.4f} after {result.completed_steps} steps.", flush=True)
    print(f"Checkpoint: {result.checkpoint}", flush=True)


if __name__ == "__main__":
    main()
