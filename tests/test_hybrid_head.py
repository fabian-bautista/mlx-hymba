"""Shape tests for HymbaBlock, the parallel attention + Mamba head."""

from __future__ import annotations

import mlx.core as mx
import pytest

from mlx_hymba.layers.hybrid_head import HymbaBlock
from mlx_hymba.layers.rope import build_rope


def _make_block(reuse_kv: bool):
    rope = build_rope(
        head_dim=64,
        max_position_embeddings=8192,
        orig_max_position_embeddings=2048,
        base=10000.0,
        rope_type="ntk",
    )
    return HymbaBlock(
        hidden_size=1600,
        intermediate_size=3200,
        num_attention_heads=25,
        num_key_value_heads=5,
        kq_head_dim=64,
        v_head_dim=128,
        rope=rope,
        dt_rank=100,
        ssm_state_size=16,
        conv_kernel_size=4,
        reuse_kv=reuse_kv,
    )


def test_block_owner_shapes():
    """Non-reuse layer: outputs (B, T, H) and publishes (K, V)."""
    block = _make_block(reuse_kv=False)
    B_, T_ = 1, 4
    h = mx.random.normal(shape=(B_, T_, 1600))
    out, (k, v) = block(h)
    assert out.shape == (B_, T_, 1600), f"got {out.shape}"
    assert k.shape == (B_, 5, T_, 64), f"got {k.shape}"
    assert v.shape == (B_, 5, T_, 128), f"got {v.shape}"
    assert mx.all(mx.isfinite(out)).item()


def test_block_consumer_uses_upstream_kv():
    """reuse_kv=True receives K, V from an upstream layer; ignores its own."""
    block = _make_block(reuse_kv=True)
    B_, T_ = 1, 4
    h = mx.random.normal(shape=(B_, T_, 1600))
    k_up = mx.random.normal(shape=(B_, 5, T_, 64))
    v_up = mx.random.normal(shape=(B_, 5, T_, 128))
    out, (k, v) = block(h, kv_last_layer=(k_up, v_up))
    assert out.shape == (B_, T_, 1600)
    # The block should re-emit the upstream tensors as its own (K, V).
    assert mx.array_equal(k, k_up).item()
    assert mx.array_equal(v, v_up).item()


def test_block_consumer_requires_kv_last_layer():
    """reuse_kv=True without kv_last_layer should fail loudly."""
    block = _make_block(reuse_kv=True)
    h = mx.random.normal(shape=(1, 4, 1600))
    with pytest.raises(ValueError):
        block(h, kv_last_layer=None)


def test_block_latent_dim_math():
    """The latent_dim attribute should match the documented formula."""
    owner = _make_block(reuse_kv=False)
    consumer = _make_block(reuse_kv=True)
    # owner: intermediate + attn + k + v = 3200 + 1600 + 320 + 640 = 5760
    assert owner.latent_dim == 5760, f"owner latent_dim = {owner.latent_dim}"
    # consumer: intermediate + attn = 3200 + 1600 = 4800
    assert consumer.latent_dim == 4800, f"consumer latent_dim = {consumer.latent_dim}"
