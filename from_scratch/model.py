"""Decoder-only transformer: RMSNorm, RoPE, SwiGLU, grouped-query attention.

Attention uses PyTorch scaled-dot-product attention. KV cache stores keys and
values after RoPE, at the grouped-query width, and generation appends one step
at a time. Input and output embeddings are tied by default.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
import torch.nn.functional as F
from torch import nn

from from_scratch.config import ModelConfig
from from_scratch.sampling import sample_token

KVCache = tuple[torch.Tensor, torch.Tensor]


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        original = hidden.dtype
        as_float = hidden.float()
        variance = as_float.pow(2).mean(dim=-1, keepdim=True)
        normalized = as_float * torch.rsqrt(variance + self.eps)
        return (self.weight * normalized).to(original)


def _rope_cos_sin(
    offset: int,
    seq_len: int,
    head_dim: int,
    theta: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / half)
    )
    positions = torch.arange(offset, offset + seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    return torch.cos(freqs).to(dtype), torch.sin(freqs).to(dtype)


def _apply_rope(hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # hidden is [batch, heads, seq, dim]. cos/sin are [seq, dim/2].
    half = hidden.shape[-1] // 2
    first = hidden[..., :half]
    second = hidden[..., half:]
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    rotated = torch.cat((first * cos - second * sin, first * sin + second * cos), dim=-1)
    return rotated


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.repeats = config.n_heads // config.n_kv_heads
        self.dropout = config.dropout
        self.q_proj = nn.Linear(config.d_model, config.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.n_heads * self.head_dim, config.d_model, bias=False)

    def forward(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None,
        kv_cache: KVCache | None,
        use_cache: bool,
    ) -> tuple[torch.Tensor, KVCache | None]:
        batch, seq_len, _ = hidden.shape
        query = self.q_proj(hidden).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        key = self.k_proj(hidden).view(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        value = self.v_proj(hidden).view(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        query = _apply_rope(query, cos, sin)
        key = _apply_rope(key, cos, sin)

        if kv_cache is not None:
            past_key, past_value = kv_cache
            key = torch.cat((past_key, key), dim=2)
            value = torch.cat((past_value, value), dim=2)
        new_cache = (key, value) if use_cache else None

        if self.repeats != 1:
            key = key.repeat_interleave(self.repeats, dim=1)
            value = value.repeat_interleave(self.repeats, dim=1)

        key_len = key.shape[2]
        dropout = self.dropout if self.training else 0.0
        fast_causal = attention_mask is None and seq_len == key_len and seq_len > 1
        if fast_causal:
            attended = F.scaled_dot_product_attention(query, key, value, dropout_p=dropout, is_causal=True)
        else:
            mask = _attention_bias(query, attention_mask, key_len)
            attended = F.scaled_dot_product_attention(
                query, key, value, attn_mask=mask, dropout_p=dropout, is_causal=False
            )
        attended = attended.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        return self.o_proj(attended), new_cache


def _attention_bias(
    query: torch.Tensor,
    attention_mask: torch.Tensor | None,
    key_len: int,
) -> torch.Tensor | None:
    """Additive causal mask. ``attention_mask`` is 1 for real tokens, shape [batch, key_len]."""

    batch, _heads, query_len, _dim = query.shape
    if query_len == 1 and attention_mask is None:
        return None
    device = query.device
    query_pos = torch.arange(key_len - query_len, key_len, device=device)
    key_pos = torch.arange(key_len, device=device)
    allowed = key_pos.view(1, 1, 1, key_len) <= query_pos.view(1, 1, query_len, 1)
    allowed = allowed.expand(batch, 1, query_len, key_len)
    if attention_mask is not None:
        if attention_mask.shape != (batch, key_len):
            raise ValueError(
                f"attention_mask must have shape {(batch, key_len)}, got {tuple(attention_mask.shape)}"
            )
        valid = attention_mask.to(device=device).bool().view(batch, 1, 1, key_len)
        allowed = allowed & valid
    bias = torch.zeros(batch, 1, query_len, key_len, device=device, dtype=query.dtype)
    return bias.masked_fill(~allowed, torch.finfo(query.dtype).min)


class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.up = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.down = nn.Linear(config.d_ff, config.d_model, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(hidden)) * self.up(hidden))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, config.rms_norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.mlp_norm = RMSNorm(config.d_model, config.rms_norm_eps)
        self.mlp = SwiGLU(config)

    def forward(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None,
        kv_cache: KVCache | None,
        use_cache: bool,
    ) -> tuple[torch.Tensor, KVCache | None]:
        residual, new_cache = self.attn(
            self.attn_norm(hidden),
            cos,
            sin,
            attention_mask,
            kv_cache,
            use_cache,
        )
        hidden = hidden + residual
        hidden = hidden + self.mlp(self.mlp_norm(hidden))
        return hidden, new_cache


class TransformerLM(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_embed = nn.Embedding(config.vocab_size, config.d_model, padding_idx=config.pad_id)
        self.layers = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layers))
        self.norm = RMSNorm(config.d_model, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.gradient_checkpointing = False
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].zero_()
        self.tie_weights()

    def tie_weights(self) -> None:
        if self.config.tie_embeddings:
            self.lm_head.weight = self.tok_embed.weight

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.gradient_checkpointing = enabled

    def num_parameters(self, trainable_only: bool = False) -> int:
        parameters = self.parameters()
        if trainable_only:
            parameters = (param for param in parameters if param.requires_grad)
        return sum(param.numel() for param in parameters)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        kv_caches: list[KVCache] | None = None,
        use_cache: bool | None = None,
    ) -> tuple[torch.Tensor, list[KVCache] | None]:
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must have shape [batch, seq], got {tuple(input_ids.shape)}")
        if use_cache is None:
            use_cache = not self.training
        if kv_caches is not None and attention_mask is not None:
            raise ValueError("Pass either a KV cache or an attention mask, not both.")
        if self.gradient_checkpointing and self.training and kv_caches is not None:
            raise ValueError("KV cache is not used while gradient checkpointing is training.")

        batch, seq_len = input_ids.shape
        if attention_mask is not None and torch.all(attention_mask == 1):
            attention_mask = None

        hidden = self.tok_embed(input_ids)
        offset = 0 if kv_caches is None else int(kv_caches[0][0].shape[2])
        cos, sin = _rope_cos_sin(
            offset,
            seq_len,
            self.config.head_dim,
            self.config.rope_theta,
            hidden.device,
            hidden.dtype,
        )

        new_caches: list[KVCache] | None = [] if use_cache else None
        for index, layer in enumerate(self.layers):
            cache = None if kv_caches is None else kv_caches[index]
            if self.gradient_checkpointing and self.training:
                def run_layer(
                    layer_input: torch.Tensor,
                    _layer: TransformerBlock = layer,
                    _cos: torch.Tensor = cos,
                    _sin: torch.Tensor = sin,
                    _mask: torch.Tensor | None = attention_mask,
                ) -> torch.Tensor:
                    output, _cache = _layer(layer_input, _cos, _sin, _mask, None, False)
                    return output

                hidden = torch.utils.checkpoint.checkpoint(run_layer, hidden, use_reentrant=False)
            else:
                hidden, layer_cache = layer(hidden, cos, sin, attention_mask, cache, use_cache)
                if new_caches is not None and layer_cache is not None:
                    new_caches.append(layer_cache)

        logits = self.lm_head(self.norm(hidden))
        return logits, new_caches

    @torch.no_grad()
    def generate_stream(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_id: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Iterator[torch.Tensor]:
        """Yield the next token id tensor of shape ``[batch]`` until ``max_new_tokens`` or EOS."""

        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, seq]")

        was_training = self.training
        self.eval()
        try:
            caches: list[KVCache] | None = None
            generated = input_ids
            for _ in range(max_new_tokens):
                step_ids = generated if caches is None else generated[:, -1:]
                logits, caches = self.forward(step_ids, kv_caches=caches, use_cache=True)
                next_id = sample_token(logits[:, -1, :], temperature, top_k, top_p, generator)
                yield next_id
                generated = torch.cat((generated, next_id.unsqueeze(1)), dim=1)
                if eos_id is not None and bool(torch.all(next_id == eos_id)):
                    break
        finally:
            self.train(was_training)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_id: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        generated = input_ids
        for token in self.generate_stream(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_id=eos_id,
            generator=generator,
        ):
            generated = torch.cat((generated, token.unsqueeze(1)), dim=1)
        return generated
