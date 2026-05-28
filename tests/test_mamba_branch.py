"""Shape + behavior tests for the Mamba branch and its selective scan."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

from mlx_hymba.layers.mamba_block import MambaBranch, selective_scan


def _np_selective_scan_ref(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False):
    """Numpy reference of the selective scan, for parity checking."""
    if delta_bias is not None:
        delta = delta + delta_bias[None, :, None]
    if delta_softplus:
        delta = np.log1p(np.exp(delta))

    b_dim, d_dim, length = u.shape
    n_dim = A.shape[-1]

    deltaA = np.exp(delta[..., None] * A[None, :, None, :])
    deltaB_u = delta[..., None] * B.transpose(0, 2, 1)[:, None, :, :] * u[..., None]

    h = np.zeros((b_dim, d_dim, n_dim), dtype=u.dtype)
    ys = []
    for t in range(length):
        h = deltaA[:, :, t, :] * h + deltaB_u[:, :, t, :]
        ys.append((h * C[:, None, :, t]).sum(-1))
    y = np.stack(ys, axis=-1)

    if D is not None:
        y = y + u * D[None, :, None]
    if z is not None:
        y = y * (z * (1.0 / (1.0 + np.exp(-z))))  # silu(z) = z * sigmoid(z)

    return y


def test_selective_scan_matches_numpy_reference():
    """Our MLX selective_scan must match a numpy port of the same algorithm."""
    rng = np.random.default_rng(0)
    B_, D_, L_, N_ = 2, 4, 7, 3

    u_np = rng.standard_normal((B_, D_, L_)).astype(np.float32)
    delta_np = rng.standard_normal((B_, D_, L_)).astype(np.float32)
    A_np = -rng.random((D_, N_)).astype(np.float32)
    B_np = rng.standard_normal((B_, N_, L_)).astype(np.float32)
    C_np = rng.standard_normal((B_, N_, L_)).astype(np.float32)
    D_np = rng.standard_normal((D_,)).astype(np.float32)
    z_np = rng.standard_normal((B_, D_, L_)).astype(np.float32)
    dbias_np = rng.standard_normal((D_,)).astype(np.float32) * 0.1

    y_np = _np_selective_scan_ref(
        u_np, delta_np, A_np, B_np, C_np,
        D=D_np, z=z_np, delta_bias=dbias_np, delta_softplus=True,
    )

    y_mx, _ = selective_scan(
        u=mx.array(u_np),
        delta=mx.array(delta_np),
        A=mx.array(A_np),
        B=mx.array(B_np),
        C=mx.array(C_np),
        D=mx.array(D_np),
        z=mx.array(z_np),
        delta_bias=mx.array(dbias_np),
        delta_softplus=True,
    )
    y_mx_np = np.array(y_mx)

    np.testing.assert_allclose(y_mx_np, y_np, rtol=1e-4, atol=1e-5)


def test_mamba_branch_shape():
    """Forward pass produces the same shape as the input."""
    branch = MambaBranch(
        intermediate_size=3200,
        dt_rank=100,
        ssm_state_size=16,
        conv_kernel_size=4,
    )
    B_, T_ = 1, 5
    h = mx.random.normal(shape=(B_, 3200, T_))
    g = mx.random.normal(shape=(B_, 3200, T_))
    y = branch(h, g)
    assert y.shape == (B_, 3200, T_)
    # No NaNs / Infs
    assert mx.all(mx.isfinite(y)).item()


def test_selective_scan_returns_last_state_when_asked():
    """The optional `return_last_state` path returns the final h."""
    B_, D_, L_, N_ = 1, 2, 3, 4
    u = mx.zeros((B_, D_, L_))
    delta = mx.zeros((B_, D_, L_))
    A = -mx.ones((D_, N_))
    Bm = mx.zeros((B_, N_, L_))
    Cm = mx.zeros((B_, N_, L_))
    _, state = selective_scan(u, delta, A, Bm, Cm, return_last_state=True)
    assert state.shape == (B_, D_, N_)
