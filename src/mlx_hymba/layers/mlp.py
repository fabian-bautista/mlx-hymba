"""SwiGLU MLP matching nvidia/Hymba-1.5B-Instruct.

Reference: HymbaMLP at line 1738 of reference/modeling_hymba.py. For
num_experts=1 (the case for the 1.5B model) HymbaSparseMoeBlock collapses
to a single MLP that wraps these three projections.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn


class HymbaMLP(nn.Module):
    """SwiGLU feed-forward block: down(silu(gate(x)) * up(x))."""

    def __init__(self, hidden_size: int, intermediate_size: int, hidden_act: str = "silu"):
        super().__init__()
        if hidden_act != "silu":
            raise NotImplementedError(
                f"Hymba 1.5B uses silu; got hidden_act={hidden_act!r}. "
                "Other activations would need a corresponding mlp formula."
            )
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))
