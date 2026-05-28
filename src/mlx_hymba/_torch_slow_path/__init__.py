"""
PyTorch-only slow path for Hymba's CUDA-only kernels.

NVIDIA's Hymba implementation in modeling_hymba.py imports five functions
from CUDA-only packages (`mamba_ssm`, `causal_conv1d`):

    selective_scan_fn, mamba_inner_fn,
    selective_state_update,
    causal_conv1d_fn, causal_conv1d_update

When CUDA is not available (Apple Silicon, CPU-only Linux, etc.), those
imports either fail or the resulting kernels can't execute. This module
exposes the same five names but backed by the PyTorch-only reference
implementations the upstream projects keep around for testing parity
against their CUDA kernels.

We wrap each ref so the signature is permissive (extra kwargs ignored)
because the CUDA versions accept a few extra parameters the refs do not.

Source files (read-only, vendored verbatim):
  - selective_scan_interface.py    state-spaces/mamba
  - selective_state_update.py      state-spaces/mamba
  - causal_conv1d_interface.py     Dao-AILab/causal-conv1d
"""

from __future__ import annotations

import inspect

# Vendored sources live next to this __init__.py
from .selective_scan_interface import selective_scan_ref, mamba_inner_ref
from .selective_state_update import selective_state_update_ref
from .causal_conv1d_interface import causal_conv1d_ref, causal_conv1d_update_ref


def _accept(ref):
    """Drop kwargs the ref impl does not accept, so callers written for the
    CUDA signatures don't blow up on unknown keywords."""
    sig = inspect.signature(ref)
    accepts = set(sig.parameters)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

    def wrapped(*args, **kwargs):
        if has_var_kw:
            return ref(*args, **kwargs)
        return ref(*args, **{k: v for k, v in kwargs.items() if k in accepts})
    wrapped.__name__ = ref.__name__
    wrapped.__doc__ = ref.__doc__
    return wrapped


# Public names matching what modeling_hymba.py imports from the CUDA packages
selective_scan_fn = _accept(selective_scan_ref)
mamba_inner_fn = _accept(mamba_inner_ref)
selective_state_update = _accept(selective_state_update_ref)
causal_conv1d_fn = _accept(causal_conv1d_ref)
causal_conv1d_update = _accept(causal_conv1d_update_ref)

__all__ = [
    "selective_scan_fn",
    "mamba_inner_fn",
    "selective_state_update",
    "causal_conv1d_fn",
    "causal_conv1d_update",
]
