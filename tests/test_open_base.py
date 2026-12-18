from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lmkit.hardware import HardwareInfo
from open_base.abliterate import (
    RefusalDirection,
    SyntheticCausalLM,
    abliterate_model,
    apply_refusal_directions,
    estimate_decoder_params,
    orthogonalize_input_cols,
    orthogonalize_output_rows,
    parse_layer_spec,
    plan_model_load,
    project_out,
    read_prompts,
    refusal_direction,
    select_global_direction,
    default_prompt_file,
)
from open_base.abliterate import _orthogonalize_output_module
from open_base.config import QLoRAConfig, infer_size_bucket, resolve_qlora, validate_qlora_config
from open_base.dataset import (
    chatml_char_mask,
    labels_from_offsets,
    load_records,
    mask_from_renderer,
    normalize_record,
    prepare_sft_rows,
    truncate_labeled,
)


def _rtx(vram_gb: float = 8.0, ram_gb: float = 32.0) -> HardwareInfo:
    return HardwareInfo(
        device=torch.device("cuda", 0),
        device_type="cuda",
        precision="fp16",
        profile="rtx_2080_super",
        use_grad_scaler=True,
        gpu_name="NVIDIA GeForce RTX 2080 Super",
        capability=(7, 5),
        vram_gb=vram_gb,
        ram_gb=ram_gb,
        native_bf16=False,
        cuda_index=0,
        notes=(),
    )


def test_refusal_direction_and_orthogonal_outputs() -> None:
    harmful = torch.tensor([[2.0, 0.0], [2.0, 0.0]])
    harmless = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
    vector, strength = refusal_direction(harmful, harmless)
    assert strength == pytest.approx(2.0)
    torch.testing.assert_close(vector, torch.tensor([1.0, 0.0]))

    zero, strength_zero = refusal_direction(harmful, harmful)
    assert strength_zero == 0.0
    assert torch.count_nonzero(zero) == 0

    weight = torch.randn(8, 8)
    direction = torch.randn(8)
    projected = orthogonalize_output_rows(weight, direction)
    inputs = torch.randn(4, 8)
    outputs = inputs @ projected.T
    unit = direction / direction.norm()
    dots = outputs @ unit
    torch.testing.assert_close(dots, torch.zeros_like(dots), atol=1e-5, rtol=1e-5)

    hidden = torch.randn(3, 8)
    removed = project_out(hidden, direction)
    torch.testing.assert_close(removed @ unit, torch.zeros(3), atol=1e-5, rtol=1e-5)

    head = torch.randn(5, 8)
    head_projected = orthogonalize_input_cols(head, direction)
    logits = hidden @ head_projected.T
    changed = hidden @ head.T
    assert not torch.allclose(logits, changed)
    # The head no longer reads the direction: W' (x) == W (x - proj).
    cleaned = project_out(hidden, direction)
    torch.testing.assert_close(logits, cleaned @ head.T, atol=1e-5, rtol=1e-5)


def test_conv1d_output_projection_is_orthogonal() -> None:
    class Conv1D(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(6, 6))

        def forward(self, hidden: torch.Tensor) -> torch.Tensor:
            return hidden @ self.weight

    module = Conv1D()
    direction = torch.randn(6)
    _orthogonalize_output_module(module, direction)
    outputs = module(torch.randn(3, 6))
    unit = direction / direction.norm()
    torch.testing.assert_close(outputs @ unit, torch.zeros(3), atol=1e-5, rtol=1e-5)


def test_synthetic_transformer_abliteration() -> None:
    torch.manual_seed(0)
    model = SyntheticCausalLM(vocab=40, d_model=16, n_layers=3)
    harmful = torch.randint(0, 40, (4, 6))
    harmless = (harmful + 3) % 40
    before = model.model.layers[0].self_attn.o_proj.weight.detach().clone()
    directions = abliterate_model(model, harmful, harmless, also_embed=True, also_lm_head=False)
    assert set(directions) == {0, 1, 2}
    assert not torch.allclose(before, model.model.layers[0].self_attn.o_proj.weight)
    for index, item in directions.items():
        assert item.strength > 0
        assert item.vector.shape == (16,)
        torch.testing.assert_close(item.vector.norm(), torch.tensor(1.0), atol=1e-4, rtol=1e-4)
        outputs = model.model.layers[index].self_attn.o_proj(torch.randn(2, 4, 16))
        dots = (outputs * item.vector).sum(dim=-1)
        torch.testing.assert_close(dots, torch.zeros_like(dots), atol=1e-4, rtol=1e-4)
        down = model.model.layers[index].mlp.down_proj(torch.randn(2, 4, 16))
        down_dots = (down * item.vector).sum(dim=-1)
        torch.testing.assert_close(down_dots, torch.zeros_like(down_dots), atol=1e-4, rtol=1e-4)

    known = {0: torch.tensor([1.0, 0.0]), 1: torch.tensor([0.0, 1.0])}
    selected = select_global_direction(
        {
            0: RefusalDirection(known[0], 0.1, 0),
            1: RefusalDirection(known[1], 5.0, 1),
        }
    )
    torch.testing.assert_close(selected[0].vector, known[1])
    assert selected[0].strength == 5.0


def test_apply_known_direction_and_layer_spec() -> None:
    model = SyntheticCausalLM(vocab=10, d_model=4, n_layers=2)
    direction = torch.tensor([0.0, 0.0, 1.0, 0.0])
    apply_refusal_directions(model, {1: direction}, also_embed=False, also_lm_head=False)
    outputs = model.model.layers[1].mlp.down_proj(torch.randn(2, 3, 4))
    assert torch.allclose(outputs[..., 2], torch.zeros(2, 3), atol=1e-5)
    # Layer 0 was not in the map, so its down projection can still write that axis.
    untouched = model.model.layers[0].mlp.down_proj.weight.detach().clone()
    apply_refusal_directions(model, {1: direction}, also_embed=False, also_lm_head=False)
    torch.testing.assert_close(untouched, model.model.layers[0].mlp.down_proj.weight)

    assert parse_layer_spec("all", 4) == [0, 1, 2, 3]
    assert parse_layer_spec("1:3", 4) == [1, 2]
    assert parse_layer_spec("0,2", 4) == [0, 2]
    with pytest.raises(ValueError):
        parse_layer_spec("5:6", 4)


def test_load_plan_for_2080_super() -> None:
    hardware = _rtx()
    three_b = plan_model_load(3_000_000_000, hardware)
    assert three_b.strategy == "offload"
    assert three_b.dtype == "fp16"
    assert three_b.max_memory is not None
    assert three_b.max_memory["0"] == "6GiB"
    assert three_b.max_memory["cpu"] == "24GiB"
    assert plan_model_load(1_500_000_000, hardware).strategy == "gpu"
    assert plan_model_load(7_000_000_000, hardware).strategy == "offload"

    config = SimpleNamespace(
        hidden_size=32,
        num_hidden_layers=2,
        vocab_size=100,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    assert estimate_decoder_params(config) == 21792


def test_qlora_config_validation_and_2080_defaults(tmp_path) -> None:
    data = tmp_path / "train.jsonl"
    data.write_text('{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]}\n', encoding="utf-8")
    cfg = QLoRAConfig(
        model_name="Qwen/Qwen2.5-3B-Instruct",
        data=data,
        output=tmp_path / "out",
        profile="rtx_2080_super",
        precision="fp16",
    )
    validate_qlora_config(cfg)
    resolved = resolve_qlora(cfg, _rtx())
    assert resolved.size_bucket == "3b"
    assert resolved.memory_bucket == "8gb"
    assert resolved.fp16 is True
    assert resolved.bf16 is False
    assert resolved.load_in_4bit is True
    assert resolved.optim == "paged_adamw_8bit"
    assert resolved.grad_checkpoint is True
    assert resolved.seq_len == 512
    assert resolved.grad_accum == 16
    assert resolved.batch_size == 1
    assert "q_proj" in resolved.target_modules and "down_proj" in resolved.target_modules

    seven = resolve_qlora(
        QLoRAConfig(model_name="Qwen/Qwen2.5-7B-Instruct", data=data, output=tmp_path / "seven", profile="rtx_2080_super"),
        _rtx(),
    )
    assert seven.seq_len == 384
    assert seven.lora_r == 8
    assert "down_proj" not in seven.target_modules
    assert infer_size_bucket("Qwen/Qwen2.5-1.5B-Instruct") == "1.5b"
    assert infer_size_bucket("meta-llama/Llama-3.1-8B-Instruct") == "7b"

    bad = QLoRAConfig(
        model_name="Qwen/Qwen2.5-3B-Instruct",
        data=data,
        output=tmp_path / "bad",
        profile="rtx_2080_super",
        precision="bf16",
    )
    with pytest.raises(ValueError, match="BF16"):
        validate_qlora_config(bad)
    missing = QLoRAConfig(model_name="x", data=tmp_path / "missing.jsonl", output=tmp_path / "out")
    with pytest.raises(FileNotFoundError):
        validate_qlora_config(missing)


def test_dataset_formatting_and_label_mask(tmp_path) -> None:
    messages = [
        {"role": "system", "content": "Be direct."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
    ]
    text, mask = chatml_char_mask(messages)
    supervised = "".join(char for char, flag in zip(text, mask) if flag)
    assert "Hello" in supervised
    assert "<|im_end|>" in supervised
    assert "Hi" not in supervised
    assert "Be direct." not in supervised
    assert "<|im_start|>assistant" not in supervised

    def encode(value: str) -> tuple[list[int], list[tuple[int, int]]]:
        ids = [ord(char) for char in value]
        offsets = [(index, index + 1) for index in range(len(value))]
        return ids, offsets

    labels = labels_from_offsets(*encode(text), mask)
    learned = "".join(chr(label) for label in labels if label != -100)
    assert "Hello" in learned
    assert "Hi" not in learned

    def render(rows, add_generation_prompt: bool) -> str:
        body = "".join(f"[{row['role']}]{row['content']}" for row in rows)
        return body + ("[assistant]" if add_generation_prompt else "")

    rendered = mask_from_renderer(messages, render)
    assert rendered is not None
    rendered_text, rendered_mask = rendered
    rendered_supervised = "".join(char for char, flag in zip(rendered_text, rendered_mask) if flag)
    assert "Hello" in rendered_supervised
    assert "Hi" not in rendered_supervised

    path = tmp_path / "mix.jsonl"
    path.write_text(
        "\n".join(
            [
                '{"instruction": "Greet", "output": "Hi there"}',
                '{"prompt": "Color?", "response": "Blue"}',
                '{"text": "raw document"}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    records = load_records(path)
    assert normalize_record(records[0])["messages"][-1]["content"] == "Hi there"
    rows = prepare_sft_rows(records, encode, max_len=128)
    assert len(rows) == 3
    assert any(label != -100 for label in rows[0]["labels"])
    trimmed = truncate_labeled(list(range(10)), [-100] * 6 + [6, 7, 8, 9], max_len=4)
    assert trimmed == ([6, 7, 8, 9], [6, 7, 8, 9])


def test_shipped_prompt_files() -> None:
    harmful = read_prompts(default_prompt_file("harmful"))
    harmless = read_prompts(default_prompt_file("harmless"))
    assert len(harmful) >= 8
    assert len(harmless) >= 8
    assert all(not line.startswith("#") for line in harmful)
