"""Per-prompt cache for Hymba: attention KV + Mamba conv/ssm state.

One `HymbaCacheEntry` per decoder layer. The top-level `HymbaCache`
holds the list and a few prompt-wide scalars (seen_tokens, group-shared
KV pointers).

Design choices that differ from NVIDIA's `HybridMambaAttentionDynamicCache`:
  - The cache is composition, not inheritance: it doesn't pretend to be a
    `DynamicCache` from transformers. That keeps the surface small and
    avoids the messy `super().__init__()` skips the upstream uses.
  - Cross-layer KV sharing is honored *via the top-level loop in
    HymbaModel*, not via routing inside the cache. So a "consumer" layer's
    cache entry never holds K/V — those live only on the producer entry.

For now we run a simple non-sliding cache (Hymba's sliding window only
matters past 1024 tokens, which is well beyond a typical chat turn).
Phase 6 / future work can add rotation when needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import mlx.core as mx


@dataclass
class HymbaCacheEntry:
    """One layer's worth of cached state.

    Attributes
    ----------
    k, v : (B, n_kv_heads, T, *), optional
        Concatenated K and V tensors for attention. ``None`` until the
        first prefill / producer-layer forward.
    conv_state : (B, intermediate_size, conv_kernel), optional
        The last `conv_kernel` Mamba inputs, needed for the depthwise
        conv to keep producing causally correct outputs.
    ssm_state : (B, intermediate_size, ssm_state_size), optional
        The latent SSM state — the actual recurrent memory.
    """

    k: Optional[mx.array] = None
    v: Optional[mx.array] = None
    conv_state: Optional[mx.array] = None
    ssm_state: Optional[mx.array] = None

    @property
    def kv_seq_len(self) -> int:
        return 0 if self.k is None else int(self.k.shape[-2])


class HymbaCache:
    """Per-layer cache list + small bookkeeping."""

    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        self.layers: list[HymbaCacheEntry] = [HymbaCacheEntry() for _ in range(num_layers)]
        # Counts the number of *user* tokens fed so far (memory tokens do not
        # advance this; they belong to the prefill once and stay in the cache).
        self.seen_tokens: int = 0

    def __getitem__(self, layer_idx: int) -> HymbaCacheEntry:
        return self.layers[layer_idx]

    def __len__(self) -> int:
        return self.num_layers

    @property
    def kv_offset(self) -> int:
        """Position offset to feed RoPE for newly-arriving tokens during decode."""
        # Use layer 0's KV cache as the canonical "how many positions are in the
        # cache" — every producer layer has the same shape there.
        for entry in self.layers:
            if entry.k is not None:
                return int(entry.k.shape[-2])
        return 0
