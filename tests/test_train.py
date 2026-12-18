from __future__ import annotations

from pathlib import Path

import torch

from from_scratch.checkpoint import load_run
from from_scratch.config import ModelConfig, resolve_train_defaults
from from_scratch.train import TrainConfig, run_training
from lmkit.hardware import HardwareInfo, detect_hardware
from lmkit.schedule import cosine_warmup_lr


def _cpu_hardware() -> HardwareInfo:
    return detect_hardware(device="cpu", precision="fp32", profile="cpu", use_env=False)


def _config(tmp_path: Path, **overrides: object) -> TrainConfig:
    data = tmp_path / "corpus.txt"
    if not data.exists():
        data.write_text("the cat sat on the mat. " * 80, encoding="utf-8")
    base = dict(
        mode="pretrain",
        preset="tiny",
        data=data,
        output=tmp_path / "run",
        tokenizer=None,
        vocab_size=280,
        steps=8,
        batch_size=4,
        grad_accum=1,
        seq_len=16,
        lr=3e-3,
        warmup_steps=0,
        weight_decay=0.0,
        grad_checkpoint=False,
        precision="fp32",
        profile="cpu",
        device="cpu",
        seed=7,
        save_every=0,
        resume=None,
        overwrite=True,
        tokenizer_max_bytes=100_000,
        max_train_tokens=None,
        num_workers=0,
        grad_clip=1.0,
        min_lr_ratio=0.1,
        dropout=0.0,
        log_every=1,
        shuffle=False,
        cuda_index=None,
        vram_gb=None,
        ram_gb=None,
        model_config=ModelConfig(
            vocab_size=280,
            d_model=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            max_seq_len=16,
            dropout=0.0,
            pad_id=0,
        ),
    )
    base.update(overrides)
    return TrainConfig(**base)  # type: ignore[arg-type]


def test_cosine_schedule_endpoints() -> None:
    assert cosine_warmup_lr(0, 10, 0, 1e-3) == 1e-3
    assert cosine_warmup_lr(0, 100, 10, 1.0) == 0.1
    assert cosine_warmup_lr(9, 100, 10, 1.0) == 1.0
    end = cosine_warmup_lr(99, 100, 10, 1.0, min_lr_ratio=0.1)
    assert abs(end - 0.1) < 1e-9
    middle = cosine_warmup_lr(50, 100, 0, 1.0, min_lr_ratio=0.1)
    assert 0.1 < middle < 1.0


def test_rtx_2080_defaults_for_medium() -> None:
    hardware = HardwareInfo(
        device=torch.device("cuda", 0),
        device_type="cuda",
        precision="fp16",
        profile="rtx_2080_super",
        use_grad_scaler=True,
        gpu_name="NVIDIA GeForce RTX 2080 Super",
        capability=(7, 5),
        vram_gb=8.0,
        ram_gb=32.0,
        native_bf16=False,
        cuda_index=0,
        notes=(),
    )
    defaults = resolve_train_defaults("medium", hardware)
    assert defaults.batch_size == 1
    assert defaults.seq_len == 512
    assert defaults.grad_checkpoint is True
    assert defaults.grad_accum >= 8
    cpu_defaults = resolve_train_defaults("tiny", _cpu_hardware())
    assert cpu_defaults.seq_len <= 256


def test_loss_decreases_and_checkpoint_round_trip(tmp_path: Path) -> None:
    result = run_training(_config(tmp_path, steps=40, save_every=20))
    assert len(result.losses) == 40
    assert result.losses[-1] < result.losses[0] * 0.85, result.losses
    model, tokenizer, payload = load_run(result.output_dir)
    assert payload["step"] == 40
    assert tokenizer.decode(tokenizer.encode("the cat sat")) == "the cat sat"
    loaded_again, _tok, payload_again = load_run(result.checkpoint)
    assert payload_again["step"] == 40
    for left, right in zip(model.state_dict().values(), loaded_again.state_dict().values()):
        if torch.is_tensor(left) and torch.is_tensor(right):
            torch.testing.assert_close(left, right)
    resumed = run_training(
        _config(
            tmp_path,
            steps=42,
            output=tmp_path / "resume",
            resume=result.output_dir,
            overwrite=True,
            save_every=0,
        )
    )
    assert resumed.completed_steps == 42
    assert (tmp_path / "resume" / "tokenizer.json").is_file()


def test_gradient_checkpoint_and_accumulation_train(tmp_path: Path) -> None:
    result = run_training(
        _config(tmp_path, steps=2, grad_checkpoint=True, grad_accum=2, batch_size=2, output=tmp_path / "ckpt")
    )
    assert len(result.losses) == 2
    assert all(loss == loss for loss in result.losses)
