"""Shape + behavior tests for the simple building blocks.

These tests don't check numerical parity against HF — that lives in
test_parity.py once the weight converter is in place. Here we just
verify the modules instantiate, accept the expected shapes, and
produce the right output shapes.
"""

from __future__ import annotations

import mlx.core as mx

from mlx_hymba.layers import HymbaMLP, MemoryTokens


def test_mlp_shapes():
    """SwiGLU returns the input hidden_size."""
    mlp = HymbaMLP(hidden_size=1600, intermediate_size=5504)
    x = mx.random.normal(shape=(2, 8, 1600))
    out = mlp(x)
    assert out.shape == (2, 8, 1600)


def test_mlp_rejects_non_silu():
    """We only ship silu for now; loud failure is preferable to silent wrong math."""
    import pytest
    with pytest.raises(NotImplementedError):
        HymbaMLP(hidden_size=8, intermediate_size=16, hidden_act="gelu")


def test_memory_tokens_prepend_strip_roundtrip():
    """Stripping after prepending returns the original sequence length."""
    mem = MemoryTokens(num_memory_tokens=128, hidden_size=1600)
    embeds = mx.random.normal(shape=(2, 5, 1600))
    extended = mem.prepend(embeds)
    assert extended.shape == (2, 128 + 5, 1600)
    stripped = mem.strip(extended)
    assert stripped.shape == embeds.shape
    # The strip should bring back the exact original tail (memory tokens
    # came at positions [0, 128)).
    assert mx.allclose(stripped, embeds).item()


def test_memory_tokens_prepend_rejects_2d():
    """Catch the easy mistake of forgetting the batch dim."""
    import pytest
    mem = MemoryTokens(num_memory_tokens=4, hidden_size=8)
    with pytest.raises(ValueError):
        mem.prepend(mx.zeros((5, 8)))
