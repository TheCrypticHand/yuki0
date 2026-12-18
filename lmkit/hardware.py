"""Runtime hardware detection.

The RTX 2080 Super profile is an explicit preset (8 GB, Turing, FP16, no native
BF16). ``auto`` inspects whatever GPU, MPS device, or CPU this process can see.
Environment variables are optional overrides, never required paths:

- ``LM_DEVICE``: ``auto``, ``cpu``, ``cuda``, or ``mps``
- ``LM_PRECISION``: ``auto``, ``fp16``, ``bf16``, or ``fp32``
- ``LM_PROFILE``: ``auto``, ``rtx_2080_super``, ``cpu``, ``cuda``, or ``mps``
- ``LM_VRAM_GB``: override detected VRAM, or declare unified memory on Apple Silicon
- ``LM_RAM_GB``: system RAM in gigabytes, used by the open-weight loader
- ``LM_CUDA_INDEX``: CUDA device index
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass

import torch

PROFILES = ("auto", "rtx_2080_super", "cpu", "cuda", "mps")
PRECISIONS = ("auto", "fp16", "bf16", "fp32")
DEVICES = ("auto", "cpu", "cuda", "mps")


@dataclass(frozen=True)
class HardwareInfo:
    """What this process should train or generate with."""

    device: torch.device
    device_type: str
    precision: str
    profile: str
    use_grad_scaler: bool
    gpu_name: str | None
    capability: tuple[int, int] | None
    vram_gb: float | None
    ram_gb: float | None
    native_bf16: bool
    cuda_index: int
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "device": str(self.device),
            "device_type": self.device_type,
            "precision": self.precision,
            "profile": self.profile,
            "use_grad_scaler": self.use_grad_scaler,
            "gpu_name": self.gpu_name,
            "capability": list(self.capability) if self.capability is not None else None,
            "vram_gb": self.vram_gb,
            "ram_gb": self.ram_gb,
            "native_bf16": self.native_bf16,
            "cuda_index": self.cuda_index,
            "notes": list(self.notes),
        }

    def format_report(self) -> str:
        capability = ".".join(str(part) for part in self.capability) if self.capability else "(none)"
        lines = [
            f"Device: {self.device}",
            f"Precision: {self.precision}",
            f"Profile: {self.profile}",
            f"GPU: {self.gpu_name or '(none)'}",
            f"Compute capability: {capability}",
            f"VRAM GiB: {self.vram_gb if self.vram_gb is not None else '(unknown)'}",
            f"RAM GiB: {self.ram_gb if self.ram_gb is not None else '(unknown)'}",
            f"Native BF16: {'yes' if self.native_bf16 else 'no'}",
            f"GradScaler: {'yes' if self.use_grad_scaler else 'no'}",
        ]
        if self.notes:
            lines.append("Notes:")
            lines.extend(f"- {note}" for note in self.notes)
        return "\n".join(lines)


def _mps_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    if backend is None:
        return False
    try:
        return bool(backend.is_available())
    except Exception:
        return False


def _env_float(name: str) -> float | None:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _env_int(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def resolve_precision(
    requested: str,
    device_type: str,
    capability: tuple[int, int] | None,
    profile: str,
) -> tuple[str, tuple[str, ...]]:
    """Pick FP16, BF16, or FP32.

    Turing GPUs such as the RTX 2080 Super report compute capability 7.5.
    Native BF16 starts at capability 8.0 (Ampere). The ``rtx_2080_super``
    profile pins FP16 even if this function is asked about a different chip.
    """

    requested = requested.lower()
    if requested not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {requested!r}")
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}, got {profile!r}")

    notes: list[str] = []
    gpu_bf16 = device_type == "cuda" and capability is not None and capability[0] >= 8

    if profile == "rtx_2080_super":
        if requested == "bf16":
            raise ValueError(
                "The RTX 2080 Super profile is Turing (compute capability 7.5) and has no native BF16. "
                "Use --precision fp16 or auto."
            )
        if device_type == "cuda":
            if requested == "fp32":
                return "fp32", tuple(notes)
            if gpu_bf16 and capability is not None and capability[0] >= 8:
                notes.append(
                    "Profile rtx_2080_super pins FP16. This GPU can do BF16; use --profile auto to select it."
                )
            return "fp16", tuple(notes)
        notes.append(
            "The RTX 2080 Super profile prefers FP16 on CUDA. Using FP32 because the active device is not CUDA."
        )
        return "fp32", tuple(notes)

    if requested == "auto":
        if device_type == "cuda":
            return ("bf16" if gpu_bf16 else "fp16"), tuple(notes)
        if device_type == "mps":
            return "fp16", tuple(notes)
        return "fp32", tuple(notes)

    if requested == "bf16":
        if device_type == "cuda" and not gpu_bf16:
            cap = ".".join(str(part) for part in capability) if capability else "unknown"
            raise ValueError(
                f"This CUDA GPU (compute capability {cap}) has no native BF16. Use --precision fp16."
            )
        if device_type != "cuda":
            notes.append("BF16 mixed precision is selected only on CUDA here. Using FP32.")
            return "fp32", tuple(notes)
        return "bf16", tuple(notes)

    if requested == "fp16":
        if device_type == "cpu":
            notes.append("FP16 mixed precision is not used on CPU. Using FP32.")
            return "fp32", tuple(notes)
        return "fp16", tuple(notes)

    return "fp32", tuple(notes)


def memory_bucket(vram_gb: float | None, device_type: str, profile: str) -> str:
    """Map a machine onto a hyperparameter bucket.

    The RTX 2080 Super profile always uses the ``8gb`` bucket when CUDA is
    active, so those defaults stay put even on a larger card. ``cpu`` is the
    bucket for CPU runs. Apple Silicon uses ``8gb`` unless ``LM_VRAM_GB`` (or
    an explicit ``vram_gb``) says how much unified memory to budget.
    """

    if profile == "rtx_2080_super" and device_type == "cuda":
        return "8gb"
    if device_type in {"cuda", "mps"}:
        if vram_gb is None:
            return "8gb"
        if vram_gb <= 10:
            return "8gb"
        if vram_gb <= 14:
            return "12gb"
        if vram_gb <= 20:
            return "16gb"
        return "24gb"
    return "cpu"


def _resolve_device_type(requested: str, cuda_index: int) -> str:
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if _mps_available():
            return "mps"
        return "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but torch.cuda.is_available() is False. "
                "Install a CUDA build of PyTorch (setup.sh / setup.ps1 do this when nvidia-smi exists) "
                "and check the NVIDIA driver."
            )
        count = torch.cuda.device_count()
        if cuda_index < 0 or cuda_index >= count:
            raise RuntimeError(f"CUDA index {cuda_index} is out of range for {count} visible device(s).")
        return "cuda"
    if requested == "mps":
        if not _mps_available():
            raise RuntimeError("MPS was requested but this PyTorch build cannot use an Apple Metal device.")
        return "mps"
    if requested == "cpu":
        return "cpu"
    raise ValueError(f"device must be one of {DEVICES}, got {requested!r}")


def detect_hardware(
    device: str | None = None,
    precision: str | None = None,
    profile: str | None = None,
    vram_gb: float | None = None,
    ram_gb: float | None = None,
    cuda_index: int | None = None,
    use_env: bool = True,
) -> HardwareInfo:
    """Resolve the device and precision for this process.

    Explicit arguments win over environment variables. With ``use_env=False``
    the environment is ignored entirely, which keeps tests deterministic.
    """

    if use_env:
        if device is None:
            device = os.environ.get("LM_DEVICE")
        if precision is None:
            precision = os.environ.get("LM_PRECISION")
        if profile is None:
            profile = os.environ.get("LM_PROFILE")
        if vram_gb is None:
            vram_gb = _env_float("LM_VRAM_GB")
        if ram_gb is None:
            ram_gb = _env_float("LM_RAM_GB")
        if cuda_index is None:
            cuda_index = _env_int("LM_CUDA_INDEX")

    device_name = (device or "auto").strip().lower()
    precision_name = (precision or "auto").strip().lower()
    profile_name = (profile or "auto").strip().lower()
    index = 0 if cuda_index is None else cuda_index

    if device_name not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}, got {device_name!r}")
    if profile_name not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}, got {profile_name!r}")
    if index < 0:
        raise ValueError("cuda_index must be >= 0")
    if vram_gb is not None and vram_gb <= 0:
        raise ValueError("vram_gb must be positive")
    if ram_gb is not None and ram_gb <= 0:
        raise ValueError("ram_gb must be positive")

    # A specific profile can imply a device when the user did not ask for one.
    requested_device = device_name
    if device_name == "auto" and profile_name in {"cpu", "cuda", "mps"}:
        requested_device = profile_name

    device_type = _resolve_device_type(requested_device, index)
    gpu_name: str | None = None
    capability: tuple[int, int] | None = None
    detected_vram: float | None = None
    if device_type == "cuda":
        gpu_name = torch.cuda.get_device_name(index)
        major, minor = torch.cuda.get_device_capability(index)
        capability = (int(major), int(minor))
        detected_vram = float(torch.cuda.get_device_properties(index).total_memory) / float(1024**3)

    if vram_gb is None:
        vram_gb = detected_vram

    selected, notes_list = resolve_precision(precision_name, device_type, capability, profile_name)
    notes = list(notes_list)
    native_bf16 = device_type == "cuda" and capability is not None and capability[0] >= 8
    if gpu_name and "2080" in gpu_name and profile_name == "auto":
        notes.append(
            "Detected an RTX 2080-class GPU. FP16 is selected (Turing has no native BF16). "
            "Pass --profile rtx_2080_super to pin the 8 GB training defaults."
        )
    if device_type == "cuda" and capability is not None and capability[0] < 8 and selected == "fp16":
        if not any("BF16" in note or "FP16" in note for note in notes):
            notes.append("Turing-class CUDA device: using FP16. Native BF16 is unavailable before compute capability 8.0.")

    torch_device = torch.device("cpu" if device_type == "cpu" else device_type)
    if device_type == "cuda":
        torch_device = torch.device("cuda", index)

    return HardwareInfo(
        device=torch_device,
        device_type=device_type,
        precision=selected,
        profile=profile_name,
        use_grad_scaler=device_type == "cuda" and selected == "fp16",
        gpu_name=gpu_name,
        capability=capability,
        vram_gb=vram_gb,
        ram_gb=ram_gb,
        native_bf16=native_bf16,
        cuda_index=index,
        notes=tuple(notes),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Show the device and precision this machine will use.")
    parser.add_argument("--profile", default=None, choices=PROFILES)
    parser.add_argument("--device", default=None, choices=DEVICES)
    parser.add_argument("--precision", default=None, choices=PRECISIONS)
    parser.add_argument("--vram-gb", type=float, default=None)
    parser.add_argument("--ram-gb", type=float, default=None)
    parser.add_argument("--cuda-index", type=int, default=None)
    parser.add_argument("--json", action="store_true", help="Print a JSON object instead of a text report.")
    args = parser.parse_args(argv)
    info = detect_hardware(
        device=args.device,
        precision=args.precision,
        profile=args.profile,
        vram_gb=args.vram_gb,
        ram_gb=args.ram_gb,
        cuda_index=args.cuda_index,
    )
    if args.json:
        print(json.dumps(info.to_dict(), indent=2))
    else:
        print(info.format_report())


if __name__ == "__main__":
    main()
