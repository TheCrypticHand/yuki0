"""Atomic file helpers. Paths are whatever the caller passes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def load_json(path: Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not contain a JSON object")
    return data


def atomic_torch_save(obj: Any, path: Path) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, temporary)
    temporary.replace(path)


def ensure_empty_or_overwrite(path: Path, overwrite: bool) -> None:
    """Create ``path`` and refuse to reuse a non-empty directory unless asked."""

    path.mkdir(parents=True, exist_ok=True)
    if overwrite:
        return
    if any(path.iterdir()):
        raise FileExistsError(
            f"{path} is not empty. Pass --overwrite to write into it, or choose a new output directory."
        )
