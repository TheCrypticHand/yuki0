from __future__ import annotations

import torch

from from_scratch.config import PRESETS, estimate_parameters
from from_scratch.model import TransformerLM
from from_scratch.config import ModelConfig


def _small_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=48,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=32,
        dropout=0.0,
        pad_id=None,
    )


def test_preset_parameter_counts() -> None:
    expected = {"tiny": 15_735_168, "small": 50_868_736, "medium": 125_264_640}
    for name, count in expected.items():
        assert estimate_parameters(PRESETS[name]) == count
        model = TransformerLM(PRESETS[name])
        assert model.num_parameters() == count
        assert model.lm_head.weight is model.tok_embed.weight
        del model


def test_forward_shape_and_padding_mask() -> None:
    torch.manual_seed(0)
    model = TransformerLM(_small_config()).eval()
    ids = torch.randint(1, 48, (2, 7))
    logits, caches = model(ids, use_cache=False)
    assert logits.shape == (2, 7, 48)
    assert caches is None
    masked, _ = model(ids, attention_mask=torch.ones_like(ids), use_cache=False)
    torch.testing.assert_close(logits, masked, atol=0, rtol=0)


def test_kv_cache_matches_full_forward_and_greedy_generation() -> None:
    torch.manual_seed(1)
    model = TransformerLM(_small_config()).eval()
    ids = torch.randint(1, 48, (2, 6))
    full, _ = model(ids, use_cache=False)
    caches = None
    steps = []
    for index in range(ids.shape[1]):
        logits, caches = model(ids[:, index : index + 1], kv_caches=caches, use_cache=True)
        steps.append(logits)
    cached = torch.cat(steps, dim=1)
    torch.testing.assert_close(full, cached, atol=1e-4, rtol=1e-4)

    prompt = ids[:1, :4]

    def greedy_uncached(tokens: torch.Tensor, steps_to_take: int) -> torch.Tensor:
        sequence = tokens
        for _ in range(steps_to_take):
            logits, _ = model(sequence, use_cache=False)
            nxt = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            sequence = torch.cat((sequence, nxt), dim=1)
        return sequence

    generated = model.generate(prompt, max_new_tokens=5, temperature=0.0)
    assert torch.equal(generated, greedy_uncached(prompt, 5))


def test_backward_and_checkpoint_loss_match() -> None:
    config = _small_config()
    ids = torch.randint(1, config.vocab_size, (2, 9))

    def one_loss(checkpoint: bool) -> float:
        torch.manual_seed(2)
        model = TransformerLM(config)
        model.set_gradient_checkpointing(checkpoint)
        model.train()
        logits, _ = model(ids[:, :-1], use_cache=False)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, config.vocab_size),
            ids[:, 1:].reshape(-1),
        )
        loss.backward()
        return float(loss.detach())

    plain = one_loss(False)
    checked = one_loss(True)
    assert abs(plain - checked) < 1e-4
