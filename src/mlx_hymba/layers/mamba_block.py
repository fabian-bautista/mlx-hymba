"""Mamba branch of HymbaBlock — selective state-space model in MLX.

Mirrors the Mamba code path in HymbaBlock.cuda_kernels_forward
(reference/modeling_hymba.py lines 1646-1705).

Unlike a standalone Mamba block, this branch does NOT own the input
projection: it receives `hidden_states` (shape (B, intermediate_size, T))
and `gate` (same shape) that HymbaBlock has already split off from the
output of its in_proj. What this module owns:
  - conv1d (depthwise causal)
  - x_proj  (dt, B, C extraction from the SSM hidden states)
  - dt_proj (continuous time-step projection)
  - A_log, D (SSM state matrices)
  - inner layernorms (dt, B, C)

The SSM forward is implemented with a pure-MLX selective scan (slow
path semantics, no CUDA kernels). When MLX adds a fast scan primitive
we can swap it in here without changing the surrounding code.
"""

from __future__ import annotations

from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn


@mx.compile
def _scan_step(h: mx.array, deltaA_t: mx.array, deltaB_u_t: mx.array, C_t: mx.array):
    """One step of the selective scan, JIT-compiled by MLX.

    Shapes:
      h            : (B, D, N)   prior hidden state
      deltaA_t     : (B, D, N)   discrete transition matrix for step t
      deltaB_u_t   : (B, D, N)   discrete input term for step t
      C_t          : (B, N)      output projection vector for step t

    Returns:
      new_h        : (B, D, N)   updated state
      y_t          : (B, D)      output at step t
    """
    new_h = deltaA_t * h + deltaB_u_t
    y_t = mx.sum(new_h * C_t[:, None, :], axis=-1)
    return new_h, y_t


def selective_scan(
    u: mx.array,            # (B, D, L)  input to the SSM
    delta: mx.array,        # (B, D, L)  discrete time steps
    A: mx.array,            # (D, N)     state matrix (negative)
    B: mx.array,            # (B, N, L)  input weights
    C: mx.array,            # (B, N, L)  output weights
    D: Optional[mx.array] = None,  # (D,)        skip connection
    z: Optional[mx.array] = None,  # (B, D, L)   gate (sigmoid-applied via silu)
    delta_bias: Optional[mx.array] = None,  # (D,)
    delta_softplus: bool = False,
    return_last_state: bool = False,
    initial_state: Optional[mx.array] = None,  # (B, D, N) state to seed the scan
) -> Tuple[mx.array, Optional[mx.array]]:
    """Reference-style selective scan in pure MLX.

    Equivalent to mamba_ssm.ops.selective_scan_interface.selective_scan_ref
    in PyTorch, used by Hymba's cuda_kernels_forward when fast kernels
    are unavailable.

    Parameters
    ----------
    u : (B, D, L)
        Input to the SSM (post-conv1d in Hymba).
    delta : (B, D, L)
        Discrete time-step tensor (pre-bias, pre-softplus).
    A : (D, N)
        State matrix. Typically log-parametrised then negated; pass the
        already-negated tensor here.
    B, C : (B, N, L)
        Input and output projections of the state space.
    D : (D,), optional
        Skip-connection scaling on the input.
    z : (B, D, L), optional
        Gating tensor — applied as a sigmoid (via silu) to the output.
    delta_bias : (D,), optional
        Bias added to delta before optional softplus.
    delta_softplus : bool
        If True, apply softplus to delta after adding bias.
    return_last_state : bool
        If True, also return the final hidden state of the scan.

    Returns
    -------
    y : (B, D, L)
        Output of the selective scan.
    last_state : (B, D, N), optional
        Final hidden state (only when return_last_state=True).
    """
    if delta_bias is not None:
        delta = delta + mx.expand_dims(delta_bias, axis=(0, -1))   # (1, D, 1) broadcast
    if delta_softplus:
        # softplus(x) = log(1 + exp(x)); use the numerically-stable form
        delta = nn.softplus(delta)

    b_dim, d_dim, length = u.shape
    n_dim = A.shape[-1]

    # Discretise. Shapes after the unsqueeze trick: (B, D, L, N).
    #   deltaA[b, d, l, n]   = exp(delta[b, d, l] * A[d, n])
    #   deltaB_u[b, d, l, n] = delta[b, d, l] * B[b, n, l] * u[b, d, l]
    deltaA = mx.exp(mx.expand_dims(delta, axis=-1) * A[None, :, None, :])
    deltaB_u = (
        mx.expand_dims(delta, axis=-1)
        * B.transpose(0, 2, 1)[:, None, :, :]   # (B, 1, L, N)
        * mx.expand_dims(u, axis=-1)
    )

    # Sequential scan (selective, hence not directly amenable to a simple
    # cumprod-based parallel scan without numerical hacks; we keep the
    # recurrence and rely on MLX's lazy graph + a JIT-compiled step body
    # to amortise the Python loop overhead).
    if initial_state is None:
        h = mx.zeros((b_dim, d_dim, n_dim), dtype=u.dtype)
    else:
        h = initial_state.astype(u.dtype)
    ys = []
    # `_scan_step` is compiled the first time it's called, then cached;
    # subsequent invocations reuse the compiled kernel.
    for t in range(length):
        h, y_t = _scan_step(h, deltaA[:, :, t, :], deltaB_u[:, :, t, :], C[:, :, t])
        ys.append(y_t)
    y = mx.stack(ys, axis=-1)   # (B, D, L)

    if D is not None:
        y = y + u * D[None, :, None]
    if z is not None:
        y = y * nn.silu(z)

    if return_last_state:
        return y, h
    return y, None


# ---------------------------------------------------------------------------
# Step paths for incremental decoding
# ---------------------------------------------------------------------------


def causal_conv1d_step(
    x: mx.array,            # (B, D, 1)  the new input token after in_proj/split
    conv_state: mx.array,   # (B, D, K)  the rolling buffer of the last K inputs
    weight: mx.array,       # (D, K)     depthwise conv weights (one filter per channel)
    bias: Optional[mx.array] = None,  # (D,)
    activation: str = "silu",
) -> Tuple[mx.array, mx.array]:
    """O(1) update of a depthwise causal Conv1d during incremental decode.

    Equivalent to ``causal_conv1d.causal_conv1d_update`` from the CUDA
    package: shifts the running buffer one step left, appends the new
    input on the right, computes the dot product with the kernel.

    Parameters
    ----------
    x : (B, D, 1)
        New token (post-split from in_proj, pre-conv).
    conv_state : (B, D, K)
        Rolling buffer of the last K inputs. Returned updated.
    weight : (D, K)
        Per-channel depthwise filter.
    bias : (D,), optional
        Per-channel bias.

    Returns
    -------
    out : (B, D, 1)
        Convolved + activated output for the new token.
    new_conv_state : (B, D, K)
        Updated rolling buffer (caller stores this back in the cache).
    """
    # Shift the buffer one to the left and drop in the new input on the right.
    new_state = mx.concatenate([conv_state[:, :, 1:], x], axis=-1)   # (B, D, K)
    # Per-channel dot product with the filter.
    out = mx.sum(new_state * weight[None, :, :], axis=-1, keepdims=True)  # (B, D, 1)
    if bias is not None:
        out = out + bias[None, :, None]
    if activation == "silu":
        out = nn.silu(out)
    else:
        raise NotImplementedError(f"unsupported activation: {activation!r}")
    return out, new_state


def selective_scan_step(
    x: mx.array,            # (B, D)  the new input to the SSM (post-conv1d, no L dim)
    dt: mx.array,           # (B, D)
    A: mx.array,            # (D, N)  state matrix (negative)
    B: mx.array,            # (B, N)  input weights
    C: mx.array,            # (B, N)  output weights
    state: mx.array,        # (B, D, N) previous hidden state
    D: Optional[mx.array] = None,  # (D,) skip-connection scaling on the input
    z: Optional[mx.array] = None,  # (B, D) gate (silu-applied multiplicatively)
    dt_bias: Optional[mx.array] = None,  # (D,)
    dt_softplus: bool = True,
) -> Tuple[mx.array, mx.array]:
    """O(1) step update of the selective SSM (one token only).

    Equivalent to ``mamba_ssm.ops.triton.selective_state_update`` in the
    CUDA package: discretise (delta, A, B, x), apply the recurrence
    once, project through C, and return the new output and state.

    Parameters
    ----------
    x : (B, D)
        New input to the SSM (post-conv1d).
    dt : (B, D)
        Time step for this token (pre-bias, pre-softplus).
    A : (D, N)
        State matrix (already negated when this is called).
    B, C : (B, N)
        Per-step SSM projections.
    state : (B, D, N)
        Previous hidden state.
    D : (D,), optional
        Skip-connection scaling on x.
    z : (B, D), optional
        Gate (silu-applied).
    dt_bias : (D,), optional
    dt_softplus : bool

    Returns
    -------
    y : (B, D)
        Output for the new token.
    new_state : (B, D, N)
        Updated hidden state (caller stores this back in the cache).
    """
    if dt_bias is not None:
        dt = dt + dt_bias[None, :]
    if dt_softplus:
        dt = nn.softplus(dt)

    # Discretise: deltaA[b, d, n] = exp(dt[b, d] * A[d, n])
    deltaA = mx.exp(mx.expand_dims(dt, axis=-1) * A[None, :, :])      # (B, D, N)
    # deltaB_x[b, d, n] = dt[b, d] * B[b, n] * x[b, d]
    deltaB_x = (
        mx.expand_dims(dt, axis=-1)
        * mx.expand_dims(B, axis=1)
        * mx.expand_dims(x, axis=-1)
    )                                                                  # (B, D, N)

    new_state = deltaA * state + deltaB_x                              # (B, D, N)

    # y[b, d] = sum_n new_state[b, d, n] * C[b, n]
    y = mx.sum(new_state * mx.expand_dims(C, axis=1), axis=-1)         # (B, D)

    if D is not None:
        y = y + x * D[None, :]
    if z is not None:
        y = y * nn.silu(z)
    return y, new_state


class MambaBranch(nn.Module):
    """Mamba SSM branch inside HymbaBlock.

    Parameters
    ----------
    intermediate_size : int
        Inner dim of the Mamba branch (e.g. 3200 for the 1.5B model;
        equals ``mamba_expand * hidden_size``).
    dt_rank : int
        Rank of the discrete time-step projection (e.g. 100).
    ssm_state_size : int
        Hidden state dim of the SSM (e.g. 16).
    conv_kernel_size : int
        Depthwise conv kernel (e.g. 4).
    hidden_act : str
        Activation between the conv and the scan ("silu" only for Hymba).
    conv_bias : bool
        Whether the conv1d has a bias term.
    """

    def __init__(
        self,
        intermediate_size: int,
        dt_rank: int,
        ssm_state_size: int,
        conv_kernel_size: int = 4,
        hidden_act: str = "silu",
        conv_bias: bool = True,
        rms_norm_eps: float = 1e-6,
    ):
        super().__init__()
        if hidden_act != "silu":
            raise NotImplementedError(f"Hymba expects silu inside Mamba; got {hidden_act!r}")
        self.intermediate_size = intermediate_size
        self.dt_rank = dt_rank
        self.ssm_state_size = ssm_state_size
        self.conv_kernel_size = conv_kernel_size

        # Depthwise causal conv. groups=in_channels=out_channels means each
        # channel has its own kernel.
        self.conv1d = nn.Conv1d(
            in_channels=intermediate_size,
            out_channels=intermediate_size,
            kernel_size=conv_kernel_size,
            bias=conv_bias,
            groups=intermediate_size,
            padding=conv_kernel_size - 1,
        )

        # SSM parameter projections.
        self.x_proj = nn.Linear(intermediate_size, dt_rank + 2 * ssm_state_size, bias=False)
        self.dt_proj = nn.Linear(dt_rank, intermediate_size, bias=True)

        # State matrix log-parametrisation. Initialized to log(arange(1, N+1))
        # broadcast across D rows, matching the upstream init.
        a = mx.arange(1, ssm_state_size + 1, dtype=mx.float32)         # (N,)
        a = mx.broadcast_to(a[None, :], (intermediate_size, ssm_state_size))
        self.A_log = mx.log(a)
        self.D = mx.ones((intermediate_size,))

        # Inner layernorms used by Hymba to stabilise the dt, B, C tensors.
        self.dt_norm = nn.RMSNorm(dt_rank, eps=rms_norm_eps)
        self.B_norm = nn.RMSNorm(ssm_state_size, eps=rms_norm_eps)
        self.C_norm = nn.RMSNorm(ssm_state_size, eps=rms_norm_eps)

    def __call__(
        self,
        hidden_states: mx.array,    # (B, intermediate_size, T)  post-split from in_proj
        gate: mx.array,             # (B, intermediate_size, T)  z input to the scan
        cache=None,                 # HymbaCacheEntry | None
    ) -> mx.array:
        """Run the Mamba branch (conv1d -> SSM scan -> gated output).

        If ``cache`` is provided and ``T == 1`` we use the O(1) step
        paths (``causal_conv1d_step`` + ``selective_scan_step``) and
        update the cache's ``conv_state`` / ``ssm_state`` in place.

        Otherwise we run the full prefill: depthwise conv across the whole
        sequence + selective scan. When a cache is provided in the prefill
        case we also seed it with the final conv buffer and SSM state so
        that the next decode call can use the step paths.

        Returns the scan output of shape (B, intermediate_size, T). The
        caller (HymbaBlock) then layer-norms this and averages with the
        attention branch.
        """
        b, c, t = hidden_states.shape

        # ============================================================
        # Decode path: T == 1 with a primed cache → step kernels (O(1))
        # ============================================================
        if cache is not None and t == 1 and cache.ssm_state is not None:
            return self._step_forward(hidden_states, gate, cache)

        # ============================================================
        # Prefill path: full scan (also primes the cache when given one).
        # If the cache has previous conv_state / ssm_state (because this
        # is a chunked prefill — the caller already processed earlier
        # chunks), we stitch them into this chunk so the depthwise conv
        # and the SSM scan stay continuous with the prior history.
        # ============================================================

        prior_conv_state = cache.conv_state if cache is not None else None
        prior_ssm_state = cache.ssm_state if cache is not None else None

        # ---- 1. Depthwise causal conv ----
        # If there's a prior conv_state (chunked prefill, chunk > 1), prepend
        # it on the time axis so the convolution kernel sees the previous K-1
        # inputs. The conv already has padding=K-1 on the left, but that
        # padding is zero — we need real history. So we prepend the prior
        # state, run the conv WITHOUT extra left padding, then trim.
        if prior_conv_state is not None:
            # prior_conv_state is (B, C, K). Stitch it to the front of
            # hidden_states on the time axis.
            stitched = mx.concatenate([prior_conv_state, hidden_states], axis=-1)
            h_in = stitched.transpose(0, 2, 1)             # (B, K+T, C)
            # No need for extra left padding from the conv layer; we already
            # provided the history via the stitched buffer. Re-create a conv
            # with padding=0 and reuse the existing weights/bias.
            conv_out_full = mx.conv_general(
                h_in,
                self.conv1d.weight,
                stride=1,
                padding=0,
                groups=self.intermediate_size,
            )
            if self.conv1d.bias is not None:
                conv_out_full = conv_out_full + self.conv1d.bias
            # The valid causal outputs for the T new tokens are the last T
            # outputs of the conv (the first ones correspond to the prior
            # history we no longer need).
            h = conv_out_full[:, -t:, :]
        else:
            h = hidden_states.transpose(0, 2, 1)          # (B, T, C)
            h = self.conv1d(h)                            # (B, T + pad, C)
            h = h[:, :t, :]                               # causal: drop right padding
        h = nn.silu(h)
        u = h.transpose(0, 2, 1)                          # (B, C, T)

        # ---- 2. SSM parameters from u ----
        x = self.x_proj(u.transpose(0, 2, 1))             # (B, T, dt_rank + 2*N)
        dt, B_mat, C_mat = mx.split(
            x,
            [self.dt_rank, self.dt_rank + self.ssm_state_size],
            axis=-1,
        )
        dt = self.dt_norm(dt)
        B_mat = self.B_norm(B_mat)
        C_mat = self.C_norm(C_mat)
        dt = mx.matmul(dt, self.dt_proj.weight.T)         # (B, T, intermediate)
        delta_bias = self.dt_proj.bias                    # (intermediate,)
        delta = dt.transpose(0, 2, 1)                     # (B, intermediate, T)
        B_mat = B_mat.transpose(0, 2, 1)                  # (B, N, T)
        C_mat = C_mat.transpose(0, 2, 1)                  # (B, N, T)

        # ---- 3. Selective scan ----
        a = -mx.exp(self.A_log.astype(mx.float32))        # (D, N)
        return_last_state = cache is not None
        y, last_state = selective_scan(
            u=u,
            delta=delta,
            A=a,
            B=B_mat,
            C=C_mat,
            D=self.D,
            z=gate,
            delta_bias=delta_bias,
            delta_softplus=True,
            return_last_state=return_last_state,
            initial_state=prior_ssm_state,  # seed with cache for chunked prefill
        )

        # ---- 4. Prime the cache for the next decode call, if requested ----
        if cache is not None:
            # conv_state needs the LAST K inputs to the conv1d. In chunked
            # prefill, that "last K" includes tokens from previous chunks
            # (which we stitched into `stitched` above). Reconstruct from
            # the same stitched / current buffer.
            k = self.conv_kernel_size
            if prior_conv_state is not None:
                # `stitched` is (B, C, K + T). Last K columns are the new state.
                cache.conv_state = stitched[:, :, -k:]
            elif hidden_states.shape[-1] >= k:
                cache.conv_state = hidden_states[:, :, -k:]                  # (B, C, K)
            else:
                pad = mx.zeros((b, c, k - hidden_states.shape[-1]), dtype=hidden_states.dtype)
                cache.conv_state = mx.concatenate([pad, hidden_states], axis=-1)
            cache.ssm_state = last_state

        return y  # (B, intermediate_size, T)

    # ------------------------------------------------------------------
    # Internal: decode step (T = 1, cache primed)
    # ------------------------------------------------------------------
    def _step_forward(self, hidden_states, gate, cache):
        """Single-token forward using the O(1) step kernels.

        Updates ``cache.conv_state`` and ``cache.ssm_state`` in place.
        """
        # ---- 1. Conv step ----
        # weight stored as (out, K, in/groups=1); squeeze the trailing 1.
        conv_w = self.conv1d.weight.squeeze(-1)                   # (D, K)
        u_step, new_conv_state = causal_conv1d_step(
            x=hidden_states,                                       # (B, D, 1)
            conv_state=cache.conv_state,                          # (B, D, K)
            weight=conv_w,
            bias=self.conv1d.bias if self.conv1d.bias is not None else None,
            activation="silu",
        )
        cache.conv_state = new_conv_state

        # ---- 2. SSM parameters for this one token ----
        u_2d = u_step[:, :, 0]                                     # (B, D)
        x = self.x_proj(u_2d)                                      # (B, dt_rank + 2*N)
        dt, B_mat, C_mat = mx.split(
            x,
            [self.dt_rank, self.dt_rank + self.ssm_state_size],
            axis=-1,
        )
        # The inner layernorms expect a trailing feature dim; with no L
        # axis here we add and remove a singleton so the existing modules work.
        dt = self.dt_norm(dt[:, None, :])[:, 0, :]
        B_mat = self.B_norm(B_mat[:, None, :])[:, 0, :]
        C_mat = self.C_norm(C_mat[:, None, :])[:, 0, :]
        dt = mx.matmul(dt, self.dt_proj.weight.T)                  # (B, D)
        delta_bias = self.dt_proj.bias                             # (D,)

        # ---- 3. SSM step ----
        a = -mx.exp(self.A_log.astype(mx.float32))                 # (D, N)
        y, new_ssm_state = selective_scan_step(
            x=u_2d,
            dt=dt,
            A=a,
            B=B_mat,
            C=C_mat,
            state=cache.ssm_state,
            D=self.D,
            z=gate[:, :, 0],
            dt_bias=delta_bias,
            dt_softplus=True,
        )
        cache.ssm_state = new_ssm_state

        # Restore the L=1 axis for the caller.
        return y[:, :, None]
