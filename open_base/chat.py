"""Stream a local chat from a 4-bit base model plus an optional LoRA adapter.

The system prompt is whatever you pass. It is not rewritten. On CUDA the
default load is NF4 with FP16 compute, which is what fits an RTX 2080 Super.
Use ``--no-4bit`` for a floating-point model that already fits, including an
abliterated FP16 save on a larger GPU or on CPU.

Interactive commands: ``/quit``, ``/reset``, ``/system TEXT``, ``/temp FLOAT``,
``/topk INT``, ``/topp FLOAT``, ``/max INT``, ``/help``.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from pathlib import Path
from typing import Any

import torch

from lmkit.cli import configure_stdio
from lmkit.hardware import DEVICES, PRECISIONS, PROFILES, detect_hardware
from open_base.abliterate import find_token_embedding
from open_base.dataset import render_chatml


def _input_device(model: torch.nn.Module) -> torch.device:
    embedding = find_token_embedding(model)
    if embedding is not None:
        return embedding.weight.device
    return next(model.parameters()).device


def load_chat_model(
    model_name: str,
    adapter: str | None,
    load_in_4bit: bool,
    precision: str,
    trust_remote_code: bool,
    local_files_only: bool,
) -> tuple[Any, Any]:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise SystemExit(
            "Chat needs the 'transformers' package. Install it with: pip install -r requirements.txt"
        ) from exc
    if load_in_4bit and not torch.cuda.is_available():
        raise SystemExit("4-bit loading requires an NVIDIA GPU. Re-run with --no-4bit on CPU or MPS.")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
        local_files_only=local_files_only,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if load_in_4bit:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError as exc:
            raise SystemExit("4-bit chat requires bitsandbytes. Install it with: pip install bitsandbytes") from exc
        compute = torch.bfloat16 if precision == "bf16" else torch.float16
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quant,
            device_map="auto",
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )
    else:
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[precision]
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            low_cpu_mem_usage=True,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )
        if not torch.cuda.is_available():
            mps = getattr(torch.backends, "mps", None)
            use_mps = mps is not None and bool(mps.is_available()) and precision != "fp32"
            model.to("mps" if use_mps else "cpu")

    if adapter:
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise SystemExit("Loading a LoRA adapter requires peft. Install it with: pip install peft") from exc
        model = PeftModel.from_pretrained(model, adapter)
        run_path = Path(adapter) / "run.json"
        if run_path.is_file():
            saved = json.loads(run_path.read_text(encoding="utf-8"))
            trained_4bit = saved.get("load_in_4bit")
            if trained_4bit is not None and bool(trained_4bit) != load_in_4bit:
                print(
                    f"Warning: this adapter was trained with load_in_4bit={trained_4bit}, "
                    f"but this chat session uses load_in_4bit={load_in_4bit}.",
                    flush=True,
                )
    if getattr(model, "config", None) is not None:
        model.config.use_cache = True
    model.eval()
    return tokenizer, model


def _render(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    apply = getattr(tokenizer, "apply_chat_template", None)
    if apply is not None:
        try:
            return str(apply(messages, tokenize=False, add_generation_prompt=True))
        except Exception:
            pass
    return render_chatml(messages, add_generation_prompt=True)


def stream_reply(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
) -> str:
    from transformers import TextIteratorStreamer

    prompt = _render(tokenizer, messages)
    encoded = tokenizer(prompt, return_tensors="pt")
    device = _input_device(model)
    encoded = {key: value.to(device) for key, value in encoded.items()}
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    generate_kwargs: dict[str, Any] = {
        **encoded,
        "streamer": streamer,
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "use_cache": True,
    }
    if temperature > 0:
        generate_kwargs["do_sample"] = True
        generate_kwargs["temperature"] = temperature
        if top_k > 0:
            generate_kwargs["top_k"] = top_k
        if top_p < 1:
            generate_kwargs["top_p"] = top_p
    else:
        generate_kwargs["do_sample"] = False
    worker = threading.Thread(target=model.generate, kwargs=generate_kwargs)
    worker.start()
    pieces: list[str] = []
    for piece in streamer:
        print(piece, end="", flush=True)
        pieces.append(piece)
    worker.join()
    print(flush=True)
    return "".join(pieces)


def _print_help() -> None:
    print(
        "Commands: /quit, /reset, /system TEXT, /temp FLOAT, /topk INT, /topp FLOAT, /max INT, /help",
        flush=True,
    )


def chat_loop(
    model: Any,
    tokenizer: Any,
    system: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
) -> None:
    history: list[dict[str, str]] = []
    print("Local chat. The system prompt is sent as you set it. /help lists commands.", flush=True)
    while True:
        try:
            user = input("You: ")
        except EOFError:
            print(flush=True)
            return
        stripped = user.strip()
        if stripped in {"/quit", "/exit"}:
            return
        if stripped == "/help":
            _print_help()
            continue
        if stripped == "/reset":
            history.clear()
            print("History cleared.", flush=True)
            continue
        if stripped.startswith("/system"):
            system = stripped[len("/system") :].strip()
            print("System prompt updated.", flush=True)
            continue
        if stripped.startswith("/temp"):
            temperature = float(stripped.split()[1])
            print(f"temperature={temperature}", flush=True)
            continue
        if stripped.startswith("/topk"):
            top_k = int(stripped.split()[1])
            print(f"top_k={top_k}", flush=True)
            continue
        if stripped.startswith("/topp"):
            top_p = float(stripped.split()[1])
            print(f"top_p={top_p}", flush=True)
            continue
        if stripped.startswith("/max"):
            max_new_tokens = int(stripped.split()[1])
            print(f"max_new_tokens={max_new_tokens}", flush=True)
            continue
        if stripped == "":
            continue
        history.append({"role": "user", "content": user})
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.extend(history)
        print("Assistant: ", end="", flush=True)
        reply = stream_reply(model, tokenizer, messages, max_new_tokens, temperature, top_k, top_p)
        history.append({"role": "assistant", "content": reply})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chat with a 4-bit open model and an optional LoRA adapter.")
    parser.add_argument("--model", required=True, help="Base model id or a local directory.")
    parser.add_argument("--adapter", default=None, help="Optional LoRA directory produced by open_base.qlora.")
    parser.add_argument("--system", default="You are a helpful assistant.")
    parser.add_argument("--prompt", default=None, help="Single-turn prompt. If omitted, start an interactive chat.")
    parser.add_argument("--profile", choices=PROFILES, default="auto")
    parser.add_argument("--device", choices=DEVICES, default=None)
    parser.add_argument("--precision", choices=PRECISIONS, default="auto")
    parser.add_argument(
        "--4bit",
        action=argparse.BooleanOptionalAction,
        default=None,
        dest="load_in_4bit",
        help="NF4 load. Default: on when CUDA is available.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--cuda-index", type=int, default=None)
    parser.add_argument("--vram-gb", type=float, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    configure_stdio()
    args = build_parser().parse_args(argv)
    if args.prompt is None and not sys.stdin.isatty():
        raise SystemExit("No --prompt was given and stdin is not a terminal. Pass --prompt for a single turn.")
    if args.max_new_tokens < 1:
        raise SystemExit("--max-new-tokens must be >= 1")
    hardware = detect_hardware(
        device=args.device,
        precision=args.precision,
        profile=args.profile,
        cuda_index=args.cuda_index,
        vram_gb=args.vram_gb,
    )
    load_in_4bit = args.load_in_4bit
    if load_in_4bit is None:
        load_in_4bit = hardware.device_type == "cuda"
    if hardware.profile == "rtx_2080_super" and hardware.precision == "bf16":
        raise SystemExit("The RTX 2080 Super profile does not use BF16.")
    print(hardware.format_report(), flush=True)
    print(f"load_in_4bit={load_in_4bit}", flush=True)
    tokenizer, model = load_chat_model(
        args.model,
        args.adapter,
        load_in_4bit,
        hardware.precision if hardware.precision != "auto" else "fp16",
        args.trust_remote_code,
        args.local_files_only,
    )
    if args.prompt is not None:
        messages = []
        if args.system:
            messages.append({"role": "system", "content": args.system})
        messages.append({"role": "user", "content": args.prompt})
        print("Assistant: ", end="", flush=True)
        stream_reply(
            model,
            tokenizer,
            messages,
            args.max_new_tokens,
            args.temperature,
            args.top_k,
            args.top_p,
        )
        return
    chat_loop(model, tokenizer, args.system, args.max_new_tokens, args.temperature, args.top_k, args.top_p)


if __name__ == "__main__":
    main()
