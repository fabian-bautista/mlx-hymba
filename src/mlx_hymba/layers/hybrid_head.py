"""HymbaBlock — the novel parallel attention + Mamba SSM head.

This is the single decoder layer that runs attention and a Mamba SSM
*in parallel within the same layer*, sharing a single residual stream.
The outputs of the two branches are each layer-normed and then averaged
before being projected back to the model hidden size.

Reference: HymbaBlock at lines 1471-1734 of reference/modeling_hymba.py.

Forward sketch (with `attn_only_wo_proj=True`, the only configuration
HymbaBlock uses):

    h: (B, T, H)
        │
    in_proj  ── (B, latent_dim + I, T)
        │
    split → query, [key, value (if not reuse_kv)], mamba_states, gate
        │
        ├── ATTENTION ───────────► attn_out: (B, T, I)
        │                          (also publishes (K, V) for any
        │                           downstream consumer in its
        │                           kv_reuse_group)
        │
        ├── MAMBA ──────────────► scan_out: (B, I, T)
        │   (conv1d, x_proj, dt, B, C, selective scan, gate)
        │
    fuse: (norm1(attn_out) + norm2(scan_out.T)) / 2
        │
    out_proj  → (B, T, H)
"""

from __future__ import annotations

from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from .attention import HymbaAttention
from .mamba_block import MambaBranch


class HymbaBlock(nn.Module):
    """Parallel attention + Mamba block.

    Parameters
    ----------
    hidden_size : int
        Model hidden size (H, e.g. 1600).
    intermediate_size : int
        Mamba branch inner size (I = mamba_expand * hidden_size, e.g. 3200).
    num_attention_heads : int
        Number of query heads (e.g. 25).
    num_key_value_heads : int
        Number of K/V heads for GQA (e.g. 5).
    kq_head_dim : int
        Per-head dim for Q/K (e.g. 64).
    v_head_dim : int
        Per-head dim for V (e.g. 128).
    rope : nn.Module
        Rotary embedding (call ``build_rope`` to produce one).
    dt_rank : int
        Rank of the Mamba dt projection (e.g. 100).
    ssm_state_size : int
        SSM hidden state size (e.g. 16).
    conv_kernel_size : int
        Mamba conv kernel (e.g. 4).
    reuse_kv : bool
        If True, this layer does NOT project its own K and V; it expects
        ``kv_last_layer`` in forward to come from an upstream layer in
        its kv_reuse_group.
    use_in_proj_bias : bool
        Whether ``in_proj`` / ``out_proj`` have biases. Hymba: False.
    conv_bias : bool
        Whether ``conv1d`` has a bias. Hymba: True.
    rms_norm_eps : float
        Eps for RMSNorm layers.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        kq_head_dim: int,
        v_head_dim: int,
        rope: nn.Module,
        dt_rank: int,
        ssm_state_size: int,
        conv_kernel_size: int = 4,
        reuse_kv: bool = False,
        use_in_proj_bias: bool = False,
        conv_bias: bool = True,
        rms_norm_eps: float = 1e-6,
        sliding_window: Optional[int] = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.attn_hidden_size = num_attention_heads * kq_head_dim         # Q hidden
        self.k_hidden_size = num_key_value_heads * kq_head_dim            # K hidden
        # Note: Hymba derives the V per-head dim from intermediate_size,
        # so v_head_dim differs from kq_head_dim. The total V hidden is
        # num_key_value_heads * v_head_dim.
        self.v_hidden_size = num_key_value_heads * v_head_dim
        self.reuse_kv = reuse_kv

        if reuse_kv:
            self.latent_dim = self.intermediate_size + self.attn_hidden_size
        else:
            self.latent_dim = (
                self.intermediate_size
                + self.attn_hidden_size
                + self.k_hidden_size
                + self.v_hidden_size
            )

        # in_proj produces latent_dim + intermediate_size (the gate sits
        # at the end). out_proj reduces back to the model hidden size.
        self.in_proj = nn.Linear(
            hidden_size, self.latent_dim + self.intermediate_size, bias=use_in_proj_bias
        )
        self.out_proj = nn.Linear(intermediate_size, hidden_size, bias=use_in_proj_bias)

        # The attention head — owns the rotary embedding, the GQA broadcast,
        # and (when set) the sliding window that bounds its KV cache.
        self.self_attn = HymbaAttention(
            num_heads=num_attention_heads,
            num_kv_heads=num_key_value_heads,
            kq_head_dim=kq_head_dim,
            v_head_dim=v_head_dim,
            rope=rope,
            sliding_window=sliding_window,
        )

        # The Mamba branch — owns conv1d, x_proj, dt_proj, A_log, D, inner norms.
        self.mamba = MambaBranch(
            intermediate_size=intermediate_size,
            dt_rank=dt_rank,
            ssm_state_size=ssm_state_size,
            conv_kernel_size=conv_kernel_size,
            conv_bias=conv_bias,
            rms_norm_eps=rms_norm_eps,
        )

        # Normalisations applied to each branch output before the average.
        self.attn_norm = nn.RMSNorm(intermediate_size, eps=rms_norm_eps)
        self.mamba_norm = nn.RMSNorm(intermediate_size, eps=rms_norm_eps)

    def __call__(
        self,
        hidden_states: mx.array,           # (B, T, H)
        attention_mask: Optional[mx.array] = None,
        kv_last_layer: Optional[Tuple[mx.array, mx.array]] = None,
        rope_offset: int = 0,
        cache=None,                        # HymbaCacheEntry | None
    ) -> Tuple[mx.array, Tuple[mx.array, mx.array]]:
        """Run the parallel attention + Mamba block.

        Parameters
        ----------
        hidden_states : (B, T, H)
            Input to this layer (already layer-normed by the decoder).
        attention_mask : optional
            Forwarded to the attention branch.
        kv_last_layer : (K, V), optional
            Required when ``reuse_kv=True`` — the (K, V) tensors produced
            by an earlier "producer" layer in the same kv_reuse_group.
        rope_offset : int
            Position offset for RoPE (for incremental decoding).

        Returns
        -------
        contextualized : (B, T, H)
            Output of the block (before the residual add in the decoder).
        attn_key_value : (K, V)
            K and V tensors (before the GQA broadcast). A "producer" layer
            publishes these so its downstream consumers can reuse them.
        """
        b, t, _ = hidden_states.shape

        # ---- in_proj and split ----
        # Output of in_proj is (B, T, latent_dim + intermediate_size).
        proj = self.in_proj(hidden_states)
        # The gate sits at the end of the projection.
        core, gate = mx.split(proj, [self.latent_dim], axis=-1)

        if self.reuse_kv:
            # core layout: Q | mamba_hidden
            query_states, mamba_hidden = mx.split(core, [self.attn_hidden_size], axis=-1)
            key_states = None
            value_states = None
        else:
            # core layout: Q | K | V | mamba_hidden
            sizes = [
                self.attn_hidden_size,
                self.attn_hidden_size + self.k_hidden_size,
                self.attn_hidden_size + self.k_hidden_size + self.v_hidden_size,
            ]
            query_states, key_states, value_states, mamba_hidden = mx.split(core, sizes, axis=-1)

        # ---- attention branch ----
        attn_out, attn_key_value = self.self_attn(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            attention_mask=attention_mask,
            kv_last_layer=kv_last_layer,
            rope_offset=rope_offset,
            cache=cache,
        )
        # attn_out: (B, T, intermediate_size)

        # ---- Mamba branch ----
        # MambaBranch expects (B, intermediate_size, T) for both inputs.
        mamba_hidden_T = mamba_hidden.transpose(0, 2, 1)
        gate_T = gate.transpose(0, 2, 1)
        scan_out = self.mamba(mamba_hidden_T, gate_T, cache=cache)        # (B, I, T)

        # ---- fuse: average of layer-normed branches ----
        # scan_out is (B, I, T); transpose back to (B, T, I) so it matches attn_out.
        scan_out = scan_out.transpose(0, 2, 1)
        fused = 0.5 * (self.attn_norm(attn_out) + self.mamba_norm(scan_out))

        # ---- final projection ----
        contextualized = self.out_proj(fused)               # (B, T, H)
        return contextualized, attn_key_value
