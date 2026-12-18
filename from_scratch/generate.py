"""Stream tokens from a from-scratch checkpoint.

Interactive chat when stdin is a terminal. Pass ``--prompt`` for one turn,
which is what notebooks and scripts should use.

Commands inside the chat loop: ``/quit``, ``/reset``, ``/system TEXT``,
``/temp FLOAT``, ``/topk INT``, ``/topp FLOAT``, ``/max INT``, ``/help``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from from_scratch.checkpoint import load_run
from from_scratch.data import render_chat
from from_scratch.model import TransformerLM
from from_scratch.tokenizer import ByteLevelBPETokenizer
from lmkit.cli import configure_stdio
from lmkit.hardware import DEVICES, PRECISIONS, PROFILES, detect_hardware


def _prepare_model(model: TransformerLM, precision: str, device: torch.device) -> TransformerLM:
    dtype = None
    if precision == "fp16" and device.type in {"cuda", "mps"}:
        dtype = torch.float16
    elif precision == "bf16" and device.type == "cuda":
        dtype = torch.bfloat16
    if dtype is None:
        model.to(device)
    else:
        model.to(device=device, dtype=dtype)
    model.tie_weights()
    model.eval()
    return model


def _generator(device: torch.device, seed: int | None) -> torch.Generator | None:
    if seed is None:
        return None
    if device.type == "cuda":
        generator = torch.Generator(device=device)
    else:
        generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def stream_completion(
    model: TransformerLM,
    tokenizer: ByteLevelBPETokenizer,
    prompt_ids: list[int],
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    device: torch.device,
    generator: torch.Generator | None,
) -> str:
    if not prompt_ids:
        raise ValueError("Prompt tokenized to zero tokens")
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    collected: list[int] = []
    visible = ""
    for token in model.generate_stream(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_id=tokenizer.eos_id,
        generator=generator,
    ):
        token_id = int(token.reshape(-1)[0].item())
        if token_id == tokenizer.eos_id:
            break
        collected.append(token_id)
        text = tokenizer.decode(collected, skip_special_tokens=True)
        piece = text[len(visible) :]
        print(piece, end="", flush=True)
        visible = text
    print(flush=True)
    return visible


def _print_help() -> None:
    print(
        "Commands: /quit, /reset, /system TEXT, /temp FLOAT, /topk INT, /topp FLOAT, /max INT, /help",
        flush=True,
    )


def chat_loop(
    model: TransformerLM,
    tokenizer: ByteLevelBPETokenizer,
    system: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    device: torch.device,
    seed: int | None,
) -> None:
    history: list[dict[str, str]] = []
    print("From-scratch chat. /help lists commands.", flush=True)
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
        prompt = render_chat(system or None, history, add_assistant_prefix=True)
        print("Assistant: ", end="", flush=True)
        reply = stream_completion(
            model,
            tokenizer,
            tokenizer.encode(prompt),
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            device,
            _generator(device, seed),
        )
        history.append({"role": "assistant", "content": reply})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chat with a from-scratch checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="checkpoint-*.pt file or the run directory.")
    parser.add_argument("--prompt", default=None, help="Single-turn prompt. If omitted, start an interactive chat.")
    parser.add_argument("--system", default="You are a helpful assistant.")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--profile", choices=PROFILES, default="auto")
    parser.add_argument("--device", choices=DEVICES, default=None)
    parser.add_argument("--precision", choices=PRECISIONS, default="auto")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--cuda-index", type=int, default=None)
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
    )
    model, tokenizer, _payload = load_run(Path(args.checkpoint).expanduser())
    model = _prepare_model(model, hardware.precision, hardware.device)
    print(hardware.format_report(), flush=True)
    if args.prompt is not None:
        history = [{"role": "user", "content": args.prompt}]
        prompt = render_chat(args.system or None, history, add_assistant_prefix=True)
        print("Assistant: ", end="", flush=True)
        stream_completion(
            model,
            tokenizer,
            tokenizer.encode(prompt),
            args.max_new_tokens,
            args.temperature,
            args.top_k,
            args.top_p,
            hardware.device,
            _generator(hardware.device, args.seed),
        )
        return
    chat_loop(
        model,
        tokenizer,
        args.system,
        args.max_new_tokens,
        args.temperature,
        args.top_k,
        args.top_p,
        hardware.device,
        args.seed,
    )


if __name__ == "__main__":
    main()
