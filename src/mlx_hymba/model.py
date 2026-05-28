"""Top-level Hymba model in MLX.

Implements:
  - HymbaModel: embeddings + memory-token prepend + decoder loop with
    cross-layer KV-sharing routing + final layernorm + memory-token strip.
  - HymbaForCausalLM: thin wrapper that adds the LM head (tied with the
    input embeddings).

These are the modules the user-facing API in `mlx_hymba.load`,
`mlx_hymba.generate`, and `mlx_hymba.convert` ultimately produce.

Reference: HymbaModel at line 2077 and HymbaForCausalLM at line 2417 of
reference/modeling_hymba.py.

Note on cache + incremental decoding: this initial implementation runs
prefill in one shot (the full prompt at once) and does NOT yet support
the per-token decode loop with a persistent KV+SSM cache — that is
Phase 5 of the roadmap. Generation calls fall back to non-cached
forward passes for now, which is correct but slow.
"""

from __future__ import annotations

from typing import List, Optional

import mlx.core as mx
import mlx.nn as nn

from .config import HymbaConfig
from .layers.decoder import HymbaDecoderLayer
from .layers.hybrid_head import HymbaBlock
from .layers.meta_tokens import MemoryTokens
from .layers.rope import build_rope


def _consumer_to_producer(kv_reuse_group: Optional[List[List[int]]]) -> dict[int, int]:
    """Map each "consumer" layer index to its "producer" layer index.

    HF config stores ``kv_reuse_group`` as a list of lists where the first
    element of each inner list is the producer (computes K/V) and the
    rest are consumers (reuse it). This helper flattens that into a fast
    lookup ``consumer_layer_idx -> producer_layer_idx``.

    Returns an empty dict when no sharing is configured.
    """
    if not kv_reuse_group:
        return {}
    mapping: dict[int, int] = {}
    for group in kv_reuse_group:
        if not group:
            continue
        producer = group[0]
        for consumer in group[1:]:
            mapping[consumer] = producer
    return mapping


def _build_causal_mask(seq_len: int, dtype: mx.Dtype) -> mx.array:
    """Build an additive (0 / -inf) causal mask of shape (T, T)."""
    if seq_len <= 1:
        return None  # SDPA fast path handles this implicitly
    # Upper-triangular -inf, zero elsewhere.
    mask = mx.zeros((seq_len, seq_len), dtype=dtype)
    indices = mx.arange(seq_len)
    # mask[i, j] = -inf for j > i
    is_upper = indices[None, :] > indices[:, None]
    mask = mx.where(is_upper, mx.array(-mx.inf, dtype=dtype), mask)
    return mask


class HymbaModel(nn.Module):
    """Decoder stack with Hymba's memory tokens and cross-layer KV sharing."""

    def __init__(self, config: HymbaConfig):
        super().__init__()
        self.config = config

        # Derived per-head dims (config stores -1 to mean "derive").
        self.kq_head_dim = (
            config.kq_head_dim if config.kq_head_dim > 0
            else config.hidden_size // config.num_attention_heads
        )

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        if config.num_memory_tokens > 0:
            self.memory_tokens = MemoryTokens(
                num_memory_tokens=config.num_memory_tokens,
                hidden_size=config.hidden_size,
            )
        else:
            self.memory_tokens = None

        # One shared rotary embedding used by every layer.
        self.rope = build_rope(
            head_dim=self.kq_head_dim,
            max_position_embeddings=config.max_position_embeddings,
            orig_max_position_embeddings=config.orig_max_position_embeddings,
            base=config.rope_theta,
            rope_type=config.rope_type,
        )

        # Compute the consumer→producer routing once.
        self._consumer_to_producer = _consumer_to_producer(config.kv_reuse_group)

        # Build the layers. A layer is a consumer if its index appears in
        # the mapping above; otherwise it owns its K, V projections.
        self.layers: list[HymbaDecoderLayer] = []
        for i in range(config.num_hidden_layers):
            reuse_kv = i in self._consumer_to_producer
            block = HymbaBlock(
                hidden_size=config.hidden_size,
                intermediate_size=int(config.mamba_expand * config.hidden_size),
                num_attention_heads=config.num_attention_heads,
                num_key_value_heads=config.num_key_value_heads,
                kq_head_dim=self.kq_head_dim,
                v_head_dim=config.v_head_dim,
                rope=self.rope,
                dt_rank=config.mamba_dt_rank,
                ssm_state_size=config.mamba_d_state,
                conv_kernel_size=config.mamba_d_conv,
                reuse_kv=reuse_kv,
                conv_bias=config.mamba_conv_bias,
                use_in_proj_bias=config.mamba_proj_bias,
                rms_norm_eps=config.rms_norm_eps,
            )
            layer = HymbaDecoderLayer(
                hidden_size=config.hidden_size,
                mlp_intermediate_size=config.intermediate_size,
                block=block,
                rms_norm_eps=config.rms_norm_eps,
            )
            self.layers.append(layer)

        self.final_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(self, input_ids: mx.array, cache=None) -> mx.array:
        """Forward pass — prefill or decode depending on whether a cache is given.

        Parameters
        ----------
        input_ids : (B, T)
            Token ids. For incremental decoding pass a single new token
            (T=1) together with a primed ``cache``.
        cache : HymbaCache, optional
            If provided, layers use and update the cache (KV append for
            attention, conv/SSM state update for Mamba). Pass an empty
            cache for prefill; the same cache for subsequent decode steps.

        Returns
        -------
        hidden_states : (B, T, H)
            Last hidden states for the *input* positions (memory-token
            outputs are stripped before returning, but only on prefill
            since decode steps don't re-prepend them).
        """
        is_decode = cache is not None and cache.kv_offset > 0

        h = self.embed_tokens(input_ids)                            # (B, T, H)

        # Prepend memory tokens only on prefill (first call). Decode reuses
        # the cached state and feeds the new token straight in.
        if self.memory_tokens is not None and not is_decode:
            h = self.memory_tokens.prepend(h)                       # (B, M + T, H)

        seq_len = h.shape[1]
        rope_offset = cache.kv_offset if cache is not None else 0

        # Build the causal mask once (prefill only; decode T=1 needs none).
        if is_decode:
            causal_mask = None
            sliding_mask = None
        else:
            causal_mask = _build_causal_mask(seq_len, h.dtype)
            sliding_mask = None
            if self.config.sliding_window is not None and seq_len > self.config.sliding_window:
                indices = mx.arange(seq_len)
                window = mx.array(self.config.sliding_window)
                too_old = indices[None, :] < indices[:, None] - window
                sliding_mask = mx.where(
                    too_old | (indices[None, :] > indices[:, None]),
                    mx.array(-mx.inf, dtype=h.dtype),
                    mx.array(0.0, dtype=h.dtype),
                )

        global_attn_set = set(self.config.global_attn_idx or [])
        produced_kv: dict[int, tuple[mx.array, mx.array]] = {}

        for i, layer in enumerate(self.layers):
            if sliding_mask is not None and i not in global_attn_set:
                mask = sliding_mask
            else:
                mask = causal_mask

            kv_last_layer = None
            if i in self._consumer_to_producer:
                producer_idx = self._consumer_to_producer[i]
                kv_last_layer = produced_kv.get(producer_idx)
                if kv_last_layer is None:
                    raise RuntimeError(
                        f"Layer {i} expects K/V from producer layer {producer_idx} "
                        f"but the producer has not run yet (check kv_reuse_group order)."
                    )

            layer_cache = cache[i] if cache is not None else None
            h, kv = layer(
                h,
                attention_mask=mask,
                kv_last_layer=kv_last_layer,
                rope_offset=rope_offset,
                cache=layer_cache,
            )

            if i not in self._consumer_to_producer:
                produced_kv[i] = kv

        h = self.final_layernorm(h)

        # Strip memory-token outputs only on prefill (decode never prepended).
        if self.memory_tokens is not None and not is_decode:
            h = self.memory_tokens.strip(h)                         # (B, T, H)

        if cache is not None:
            cache.seen_tokens += int(input_ids.shape[-1])

        return h


class HymbaForCausalLM(nn.Module):
    """Hymba model + LM head (tied with the input embeddings by default)."""

    def __init__(self, config: HymbaConfig):
        super().__init__()
        self.config = config
        self.model = HymbaModel(config)

        if config.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def __call__(self, input_ids: mx.array, cache=None) -> mx.array:
        """Return logits of shape (B, T, vocab_size)."""
        h = self.model(input_ids, cache=cache)
        if self.lm_head is None:
            # Tied: project through the embedding matrix transpose.
            return h @ self.model.embed_tokens.weight.T
        return self.lm_head(h)
