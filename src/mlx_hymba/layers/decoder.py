"""HymbaDecoderLayer — wraps HymbaBlock and the MLP with residuals.

Reference: HymbaDecoderLayer at lines 1858-1955 of reference/modeling_hymba.py.

Forward pattern (standard pre-norm):

    residual = h
    h = input_layernorm(h)
    h, (K, V) = block(h, ...)
    h = residual + h

    residual = h
    h = pre_moe_layernorm(h)
    h = mlp(h)
    h = residual + h
"""

from __future__ import annotations

from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from .hybrid_head import HymbaBlock
from .mlp import HymbaMLP


class HymbaDecoderLayer(nn.Module):
    """One decoder layer: pre-norm residual around the block, then around the MLP."""

    def __init__(
        self,
        hidden_size: int,
        mlp_intermediate_size: int,
        block: HymbaBlock,
        rms_norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(hidden_size, eps=rms_norm_eps)
        # Upstream calls this "mamba"; we use a more descriptive attribute name
        # so the resulting state dict reads cleanly. Weight conversion remaps.
        self.block = block
        self.pre_mlp_layernorm = nn.RMSNorm(hidden_size, eps=rms_norm_eps)
        self.mlp = HymbaMLP(hidden_size=hidden_size, intermediate_size=mlp_intermediate_size)

    def __call__(
        self,
        hidden_states: mx.array,
        attention_mask: Optional[mx.array] = None,
        kv_last_layer: Optional[Tuple[mx.array, mx.array]] = None,
        rope_offset: int = 0,
        cache=None,
    ) -> Tuple[mx.array, Tuple[mx.array, mx.array]]:
        # Block (parallel attention + Mamba) — first residual.
        residual = hidden_states
        h = self.input_layernorm(hidden_states)
        h, kv = self.block(
            h,
            attention_mask=attention_mask,
            kv_last_layer=kv_last_layer,
            rope_offset=rope_offset,
            cache=cache,
        )
        hidden_states = residual + h

        # MLP — second residual.
        residual = hidden_states
        h = self.pre_mlp_layernorm(hidden_states)
        h = self.mlp(h)
        hidden_states = residual + h

        return hidden_states, kv
