from __future__ import annotations

import pytest
import torch

from lmkit.hardware import detect_hardware, memory_bucket, resolve_precision


def test_turing_auto_is_fp16_and_ampere_auto_is_bf16() -> None:
    precision, _notes = resolve_precision("auto", "cuda", (7, 5), "auto")
    assert precision == "fp16"
    precision, _notes = resolve_precision("auto", "cuda", (8, 0), "auto")
    assert precision == "bf16"
    precision, notes = resolve_precision("auto", "cpu", None, "auto")
    assert precision == "fp32"
    assert notes == ()


def test_rtx_2080_profile_pins_fp16_and_rejects_bf16() -> None:
    precision, _notes = resolve_precision("auto", "cuda", (7, 5), "rtx_2080_super")
    assert precision == "fp16"
    precision, notes = resolve_precision("auto", "cuda", (8, 6), "rtx_2080_super")
    assert precision == "fp16"
    assert any("FP16" in note for note in notes)
    with pytest.raises(ValueError, match="BF16"):
        resolve_precision("bf16", "cuda", (7, 5), "rtx_2080_super")
    with pytest.raises(ValueError, match="BF16"):
        resolve_precision("bf16", "cuda", (7, 5), "auto")


def test_cpu_detection_ignores_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LM_DEVICE", "cuda")
    info = detect_hardware(device="cpu", precision="auto", profile="auto", use_env=False)
    assert info.device_type == "cpu"
    assert info.precision == "fp32"
    assert info.use_grad_scaler is False

    for name in ("LM_DEVICE", "LM_PRECISION", "LM_PROFILE", "LM_VRAM_GB", "LM_RAM_GB", "LM_CUDA_INDEX"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LM_DEVICE", "cpu")
    from_env = detect_hardware(use_env=True)
    assert from_env.device_type == "cpu"


def test_requesting_missing_cuda_is_an_error() -> None:
    if torch.cuda.is_available():
        pytest.skip("this environment has a CUDA device")
    with pytest.raises(RuntimeError, match="CUDA"):
        detect_hardware(device="cuda", use_env=False)


def test_memory_buckets() -> None:
    assert memory_bucket(8.0, "cuda", "auto") == "8gb"
    assert memory_bucket(8.0, "cuda", "rtx_2080_super") == "8gb"
    assert memory_bucket(40.0, "cuda", "rtx_2080_super") == "8gb"
    assert memory_bucket(40.0, "cuda", "auto") == "24gb"
    assert memory_bucket(16.0, "cuda", "auto") == "16gb"
    assert memory_bucket(None, "cpu", "auto") == "cpu"
    assert memory_bucket(None, "mps", "auto") == "8gb"
    assert memory_bucket(24.0, "mps", "auto") == "24gb"


def test_cpu_profile_falls_back_when_2080_profile_has_no_gpu() -> None:
    info = detect_hardware(device="cpu", profile="rtx_2080_super", precision="auto", use_env=False)
    assert info.precision == "fp32"
    assert info.profile == "rtx_2080_super"
    assert any("FP32" in note for note in info.notes)
