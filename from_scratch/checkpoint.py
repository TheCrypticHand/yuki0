"""Checkpoint save and resume.

A run directory contains ``tokenizer.json``, ``config.json``, ``latest.json``,
and ``checkpoint-XXXXXXXX.pt`` files. Paths inside the metadata are the paths
the user passed, stored only as strings for reference. Loading always looks
next to the checkpoint for the tokenizer, so a copied run directory works on
another machine.
"""

from __future__ import annotations

import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from from_scratch.config import ModelConfig
from from_scratch.model import TransformerLM
from from_scratch.tokenizer import ByteLevelBPETokenizer
from lmkit.files import atomic_torch_save, load_json, save_json


def model_config_from_dict(payload: dict[str, Any]) -> ModelConfig:
    return ModelConfig(**payload)


def save_checkpoint(
    path: Path,
    model: TransformerLM,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    step: int,
    train_state: dict[str, Any],
    loss: float | None,
) -> None:
    scaler_state = scaler.state_dict() if hasattr(scaler, "state_dict") else {}
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    payload = {
        "version": 1,
        "step": step,
        "loss": loss,
        "model_config": asdict(model.config),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler_state,
        "train_state": train_state,
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": cuda_state,
        },
    }
    atomic_torch_save(payload, path)


def load_torch_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    try:
        payload = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location=map_location)
    if not isinstance(payload, dict) or "model" not in payload:
        raise ValueError(f"{path} is not a from-scratch training checkpoint")
    return payload


def load_model_weights(model: TransformerLM, state: dict[str, torch.Tensor]) -> None:
    model.load_state_dict(state)
    model.tie_weights()


def restore_rng(state: dict[str, Any] | None) -> None:
    if not state:
        return
    try:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        cuda_state = state.get("cuda")
        if cuda_state is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda_state)
    except Exception as exc:
        print(f"Continuing without restored RNG state ({exc}).")


def resolve_checkpoint(path: Path) -> Path:
    """Accept a checkpoint file or a run directory containing ``latest.json``."""

    path = Path(path)
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"Checkpoint path does not exist: {path}")
    pointer = path / "latest.json"
    if pointer.is_file():
        name = load_json(pointer)["checkpoint"]
        candidate = path / str(name)
        if not candidate.is_file():
            raise FileNotFoundError(f"{pointer} points at missing file {candidate}")
        return candidate
    files = sorted(path.glob("checkpoint-*.pt"))
    if not files:
        raise FileNotFoundError(f"No checkpoint-*.pt files in {path}")
    return files[-1]


def write_run_metadata(run_dir: Path, model_config: ModelConfig, preset: str, extra: dict[str, Any]) -> None:
    payload = {"preset": preset, "model": asdict(model_config), "tokenizer": "tokenizer.json"}
    payload.update(extra)
    save_json(run_dir / "config.json", payload)


def write_latest(run_dir: Path, checkpoint_name: str, step: int) -> None:
    save_json(run_dir / "latest.json", {"checkpoint": checkpoint_name, "step": step})


def load_run(path: Path, map_location: str | torch.device = "cpu") -> tuple[TransformerLM, ByteLevelBPETokenizer, dict[str, Any]]:
    checkpoint_path = resolve_checkpoint(path)
    payload = load_torch_checkpoint(checkpoint_path, map_location=map_location)
    config = model_config_from_dict(payload["model_config"])
    model = TransformerLM(config)
    load_model_weights(model, payload["model"])
    tokenizer_path = checkpoint_path.parent / "tokenizer.json"
    if not tokenizer_path.is_file():
        raise FileNotFoundError(
            f"Expected {tokenizer_path} next to {checkpoint_path.name}. "
            "Copy the whole run directory, not just the .pt file."
        )
    tokenizer = ByteLevelBPETokenizer.load(tokenizer_path)
    payload["checkpoint_path"] = str(checkpoint_path)
    return model, tokenizer, payload
