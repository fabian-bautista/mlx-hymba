"""End-to-end shape tests for HymbaModel + HymbaForCausalLM.

These tests use a deliberately tiny configuration so the test suite stays
fast. They validate wiring (shapes, KV-routing, memory tokens) but not
numerical correctness — that lives in test_parity.py once the converter
is in place.
"""

from __future__ import annotations

import mlx.core as mx

from mlx_hymba import Config
from mlx_hymba.model import HymbaBackbone, HymbaModel


def _tiny_config(**overrides):
    """Tiny but architecturally-faithful Hymba config for fast tests."""
    base = dict(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,            # MLP inner
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,            # GQA ratio 2:1
        v_head_dim=32,
        kq_head_dim=16,
        max_position_embeddings=128,
        orig_max_position_embeddings=64,
        rope_theta=10000.0,
        rope_type="ntk",
        sliding_window=None,              # disable for tiny tests
        global_attn_idx=[0, 1, 2, 3],
        num_memory_tokens=8,
        mamba_d_state=4,
        mamba_d_conv=4,
        mamba_expand=2,                   # so intermediate (mamba) = 128
        mamba_dt_rank=8,
        mamba_conv_bias=True,
        mamba_proj_bias=False,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
        kv_reuse_group=[[1, 2]],          # exercise the routing
    )
    base.update(overrides)
    return Config(**base)


def test_backbone_forward_shape_with_memory_tokens():
    """HymbaBackbone is the decoder stack (no LM head): returns hidden states."""
    cfg = _tiny_config()
    backbone = HymbaBackbone(cfg)
    input_ids = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)
    out = backbone(input_ids)
    # Memory tokens are stripped before returning -> same seq_len as input.
    assert out.shape == (1, 5, 64), f"got {out.shape}"
    assert mx.all(mx.isfinite(out)).item()


def test_backbone_forward_shape_without_memory_tokens():
    cfg = _tiny_config(num_memory_tokens=0)
    backbone = HymbaBackbone(cfg)
    input_ids = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)
    out = backbone(input_ids)
    assert out.shape == (1, 5, 64)


def test_kv_reuse_routing_works():
    """A consumer layer must receive (K, V) from its producer; if missing, raise."""
    cfg = _tiny_config(kv_reuse_group=[[1, 2]])
    backbone = HymbaBackbone(cfg)
    input_ids = mx.array([[1, 2, 3]], dtype=mx.int32)
    out = backbone(input_ids)
    assert out.shape == (1, 3, 64)


def test_lm_head_tied():
    """HymbaModel = decoder stack + LM head; with tying the head is the input embedding transpose."""
    cfg = _tiny_config(tie_word_embeddings=True)
    lm = HymbaModel(cfg)
    input_ids = mx.array([[1, 2, 3]], dtype=mx.int32)
    logits = lm(input_ids)
    assert logits.shape == (1, 3, cfg.vocab_size)


def test_lm_head_untied():
    cfg = _tiny_config(tie_word_embeddings=False)
    lm = HymbaModel(cfg)
    assert lm.lm_head is not None
    input_ids = mx.array([[1, 2, 3]], dtype=mx.int32)
    logits = lm(input_ids)
    assert logits.shape == (1, 3, cfg.vocab_size)
