"""Shape tests for HymbaAttention.

Numerical parity vs the HF reference belongs in test_parity.py.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from mlx_hymba.layers.attention import HymbaAttention


def _make_attn(sliding_window=None):
    rope = nn.RoPE(dims=64, traditional=False, base=10000.0)
    return HymbaAttention(
        num_heads=25,
        num_kv_heads=5,
        kq_head_dim=64,
        v_head_dim=128,
        rope=rope,
        sliding_window=sliding_window,
    )


def test_attention_owner_layer_shapes():
    """Owner (non-reuse) layer projects Q, K, V locally."""
    attn = _make_attn()
    B, T = 1, 4
    q = mx.random.normal(shape=(B, T, 25 * 64))     # num_heads * kq_head_dim
    k = mx.random.normal(shape=(B, T, 5 * 64))      # num_kv_heads * kq_head_dim
    v = mx.random.normal(shape=(B, T, 5 * 128))     # num_kv_heads * v_head_dim

    out, (k_cache, v_cache) = attn(q, k, v)

    assert out.shape == (B, T, 25 * 128), f"got {out.shape}"
    assert k_cache.shape == (B, 5, T, 64), f"got {k_cache.shape}"
    assert v_cache.shape == (B, 5, T, 128), f"got {v_cache.shape}"


def test_attention_consumer_layer_with_kv_reuse():
    """Consumer layer receives (K, V) from an upstream layer; ignores its own k/v inputs."""
    attn = _make_attn()
    B, T = 1, 4
    q = mx.random.normal(shape=(B, T, 25 * 64))
    # Already reshaped+rotated K, V from upstream layer
    k_upstream = mx.random.normal(shape=(B, 5, T, 64))
    v_upstream = mx.random.normal(shape=(B, 5, T, 128))

    out, (k_cache, v_cache) = attn(q, None, None, kv_last_layer=(k_upstream, v_upstream))

    assert out.shape == (B, T, 25 * 128)
    # The cache returned equals the upstream tensors exactly (consumer passes through).
    assert mx.array_equal(k_cache, k_upstream).item()
    assert mx.array_equal(v_cache, v_upstream).item()


def test_attention_consumer_requires_kv_last_layer():
    """Owner-mode missing K/V should fail loudly."""
    import pytest
    attn = _make_attn()
    q = mx.random.normal(shape=(1, 4, 25 * 64))
    with pytest.raises(ValueError):
        attn(q, None, None)  # neither local kv nor kv_last_layer


def test_attention_seq_len_one_skips_causal_mask_branch():
    """During incremental decode (T=1) we don't ask MLX for causal masking."""
    attn = _make_attn()
    q = mx.random.normal(shape=(1, 1, 25 * 64))
    k = mx.random.normal(shape=(1, 1, 5 * 64))
    v = mx.random.normal(shape=(1, 1, 5 * 128))
    out, _ = attn(q, k, v)
    assert out.shape == (1, 1, 25 * 128)
