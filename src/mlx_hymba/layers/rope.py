"""Rotary positional embedding builder for Hymba.

Hymba uses NTK-aware scaling (`rope_type="ntk"`) when the trained context
length (`orig_max_position_embeddings`, 2048 for the 1.5B model) is
extended at inference (`max_position_embeddings`, 8192). The NTK trick
rescales the RoPE base so that the high-frequency components are
preserved while the low-frequency ones stretch.

Reference: LlamaRotaryEmbedding at line 231 of reference/modeling_hymba.py.
"""

from __future__ import annotations

import mlx.nn as nn


def build_rope(
    head_dim: int,
    max_position_embeddings: int,
    orig_max_position_embeddings: int,
    base: float = 10000.0,
    rope_type: str = "ntk",
    factor: float = 2.0,
) -> nn.RoPE:
    """Build an `mlx.nn.RoPE` with the right effective base for Hymba.

    Parameters
    ----------
    head_dim : int
        Per-head dimension; equals ``hidden_size / num_attention_heads``
        when ``kq_head_dim == -1`` in the upstream config.
    max_position_embeddings : int
        Extended context length used at inference (e.g. 8192).
    orig_max_position_embeddings : int
        Context length the model was trained for (e.g. 2048).
    base : float
        The nominal RoPE base (Hymba's config: 10000.0).
    rope_type : {"default", "ntk"}
        Scaling strategy. ``"ntk"`` rescales the base so RoPE generalises
        cleanly to longer contexts; ``"default"`` leaves the base as-is.
    factor : float
        Scaling factor in the NTK formula. Upstream Hymba hardcodes this
        to 2.0; expose it here in case future Hymba variants change it.

    Returns
    -------
    mlx.nn.RoPE
        A configured rotary embedding module. Call as ``rope(x, offset=t)``.
    """
    if rope_type == "default" or max_position_embeddings <= orig_max_position_embeddings:
        effective_base = base
    elif rope_type == "ntk":
        # base * ((factor * max / orig) - (factor - 1)) ** (dim / (dim - 2))
        ratio = (factor * max_position_embeddings / orig_max_position_embeddings) - (factor - 1)
        effective_base = base * (ratio ** (head_dim / (head_dim - 2)))
    else:
        raise NotImplementedError(f"rope_type={rope_type!r} not implemented")

    return nn.RoPE(dims=head_dim, traditional=False, base=effective_base)
