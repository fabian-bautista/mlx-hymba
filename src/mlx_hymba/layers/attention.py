"""Hymba attention head — the parallel-to-Mamba branch of HymbaBlock.

Mirrors HymbaSdpaAttention from reference/modeling_hymba.py (line 1058)
with `attn_only_wo_proj=True` (the only configuration HymbaBlock uses).

That flag means:
  - This module does NOT own q_proj / k_proj / v_proj. Those projections
    happen earlier in HymbaBlock.in_proj and the resulting tensors are
    passed in as arguments.
  - It does NOT own o_proj either. The fused output (after averaging
    with the Mamba branch) is projected by HymbaBlock.out_proj.

So this module is just: reshape → RoPE → optional KV cache update →
GQA broadcast → scaled-dot-product → reshape back. It returns both the
attention output and the (K, V) tensors *before* the GQA broadcast, so a
later layer in the same kv_reuse_group can consume them.
"""

from __future__ import annotations

from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn


def _repeat_kv(x: mx.array, n_rep: int) -> mx.array:
    """Repeat heads to bridge GQA: (B, n_kv, T, D) -> (B, n_kv * n_rep, T, D)."""
    if n_rep == 1:
        return x
    b, n_kv, t, d = x.shape
    # Insert a singleton, broadcast, then collapse.
    x = mx.expand_dims(x, axis=2)                       # (B, n_kv, 1, T, D)
    x = mx.broadcast_to(x, (b, n_kv, n_rep, t, d))      # (B, n_kv, n_rep, T, D)
    return x.reshape(b, n_kv * n_rep, t, d)


class HymbaAttention(nn.Module):
    """Multi-head attention head used inside HymbaBlock.

    Parameters
    ----------
    num_heads : int
        Number of query heads (e.g. 25 for the 1.5B model).
    num_kv_heads : int
        Number of key/value heads (e.g. 5 for the 1.5B model). GQA ratio
        equals ``num_heads // num_kv_heads``.
    kq_head_dim : int
        Per-head dim for query and key. Derived as ``hidden_size /
        num_heads`` when the upstream config has ``kq_head_dim = -1``.
    v_head_dim : int
        Per-head dim for value. For Hymba this is derived as
        ``intermediate_size // num_heads`` (so v_hidden differs from k_hidden).
    rope : nn.Module
        Pre-built rotary embedding. Must implement ``__call__(x, offset=0)``
        returning a rotated tensor of the same shape as ``x``.
    sliding_window : int | None
        If provided, the attention mask is restricted to a window of this
        many tokens to the left of each query. ``None`` means full causal.
    """

    def __init__(
        self,
        num_heads: int,
        num_kv_heads: int,
        kq_head_dim: int,
        v_head_dim: int,
        rope: nn.Module,
        sliding_window: Optional[int] = None,
    ):
        super().__init__()
        if num_heads % num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
            )
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.kq_head_dim = kq_head_dim
        self.v_head_dim = v_head_dim
        self.num_kv_groups = num_heads // num_kv_heads
        self.scale = kq_head_dim ** -0.5
        self.rope = rope
        self.sliding_window = sliding_window

    def __call__(
        self,
        query_states: mx.array,
        key_states: Optional[mx.array],
        value_states: Optional[mx.array],
        attention_mask: Optional[mx.array] = None,
        kv_last_layer: Optional[Tuple[mx.array, mx.array]] = None,
        rope_offset: int = 0,
        cache=None,                  # HymbaCacheEntry | None
    ) -> Tuple[mx.array, Tuple[mx.array, mx.array]]:
        """Run attention.

        Parameters
        ----------
        query_states : (B, T, num_heads * kq_head_dim)
            Q projection from HymbaBlock.in_proj.
        key_states, value_states : (B, T, num_kv_heads * kq_head_dim), (B, T, num_kv_heads * v_head_dim)
            K and V projections from HymbaBlock.in_proj. Ignored when
            ``kv_last_layer`` is provided.
        attention_mask : (B, 1, T, T_kv) or broadcastable, optional
            Additive mask in the SDPA convention (0 to attend, large
            negative to mask). Causal is applied automatically when this
            is None and seq_len > 1.
        kv_last_layer : (K, V), optional
            Pre-computed K, V tensors from an earlier layer in the same
            kv_reuse_group. When provided, ``key_states`` and
            ``value_states`` are ignored.
        rope_offset : int
            Token offset for incremental decoding (Phase 5). 0 during prefill.

        Returns
        -------
        attn_output : (B, T, num_heads * v_head_dim)
            Fused attention output (no o_proj here; HymbaBlock.out_proj
            does that at the end of the block).
        (k_no_repeat, v_no_repeat) : (B, num_kv_heads, T, *)
            K and V before the GQA broadcast, ready to be cached or
            published to a downstream consumer layer.
        """
        b, t, _ = query_states.shape

        # ---- Q: reshape to multi-head and apply RoPE ----
        q = query_states.reshape(b, t, self.num_heads, self.kq_head_dim).transpose(0, 2, 1, 3)
        q = self.rope(q, offset=rope_offset)

        # ---- K, V: either reuse from upstream layer or project locally ----
        if kv_last_layer is not None:
            # Consumer layer in a kv_reuse_group: K/V come from the producer
            # layer (which already RoPE'd them and updated its own cache).
            k_no_repeat, v_no_repeat = kv_last_layer
        else:
            if key_states is None or value_states is None:
                raise ValueError(
                    "key_states and value_states must be provided when kv_last_layer is None"
                )
            k_new = key_states.reshape(b, t, self.num_kv_heads, self.kq_head_dim).transpose(0, 2, 1, 3)
            v_new = value_states.reshape(b, t, self.num_kv_heads, self.v_head_dim).transpose(0, 2, 1, 3)
            k_new = self.rope(k_new, offset=rope_offset)

            # If we have a primed cache, append the new K/V to it.
            if cache is not None and cache.k is not None:
                k_no_repeat = mx.concatenate([cache.k, k_new], axis=2)
                v_no_repeat = mx.concatenate([cache.v, v_new], axis=2)
            else:
                k_no_repeat, v_no_repeat = k_new, v_new

            # Persist into the cache. Sliding-window attention bounds the
            # *cached* tensors to the last `sliding_window` positions to
            # avoid linear memory growth in long conversations. Crucially,
            # we trim only what we STORE in the cache — the attention
            # below still uses the full freshly-computed (k_no_repeat,
            # v_no_repeat) so the prefill mask shape stays consistent
            # with the K/V length.
            if cache is not None:
                if (
                    self.sliding_window is not None
                    and k_no_repeat.shape[2] > self.sliding_window
                ):
                    cache.k = k_no_repeat[:, :, -self.sliding_window:, :]
                    cache.v = v_no_repeat[:, :, -self.sliding_window:, :]
                else:
                    cache.k = k_no_repeat
                    cache.v = v_no_repeat

        # ---- GQA: broadcast K, V to num_heads ----
        k = _repeat_kv(k_no_repeat, self.num_kv_groups)
        v = _repeat_kv(v_no_repeat, self.num_kv_groups)

        # ---- Attention ----
        # If the caller didn't pass a mask and we have a real prefill, MLX's
        # fast SDPA path applies a causal mask automatically when we pass
        # mask='causal'. With an explicit mask we forward it.
        if attention_mask is None and t > 1:
            attn_output = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask="causal"
            )
        else:
            attn_output = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask=attention_mask
            )

        # ---- Reshape back to (B, T, num_heads * v_head_dim) ----
        attn_output = attn_output.transpose(0, 2, 1, 3).reshape(b, t, self.num_heads * self.v_head_dim)

        return attn_output, (k_no_repeat, v_no_repeat)
