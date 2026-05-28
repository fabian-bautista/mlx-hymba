"""Learnable 'memory tokens' that Hymba prepends to every input sequence.

Hymba prepends `num_memory_tokens` (128 for the 1.5B model) trainable
embeddings at the start of each sequence. All decoder layers see the
extended sequence (B, num_memory_tokens + T, H). The memory-token outputs
are dropped at the model boundary before the LM head.

Reference: HymbaModel.__init__ line 2145, HymbaModel.forward lines
2219-2238 (prepend) and 2381-2390 (strip).

This module owns just the parameter and the prepend / strip ops; the
actual placement into the forward pass lives in `HymbaModel`.
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn


class MemoryTokens(nn.Module):
    """Learnable prefix tokens of shape (num_memory_tokens, hidden_size)."""

    def __init__(self, num_memory_tokens: int, hidden_size: int):
        super().__init__()
        self.num_memory_tokens = num_memory_tokens
        self.hidden_size = hidden_size
        # Match the upstream init: `nn.Parameter(torch.randn(M, H))`.
        # We seed with a randn-like distribution; loaded checkpoints
        # overwrite this anyway during weight conversion.
        self.weight = mx.random.normal(shape=(num_memory_tokens, hidden_size))

    def prepend(self, embeds: mx.array) -> mx.array:
        """Prepend the memory tokens to a batch of embeddings.

        Parameters
        ----------
        embeds : (B, T, H)
            Token embeddings.

        Returns
        -------
        (B, M + T, H)
            Sequence with memory tokens at positions [0, M).
        """
        if embeds.ndim != 3:
            raise ValueError(f"expected (B, T, H), got {embeds.shape}")
        b = embeds.shape[0]
        mem = mx.broadcast_to(self.weight[None, :, :], (b, self.num_memory_tokens, self.hidden_size))
        return mx.concatenate([mem, embeds], axis=1)

    def strip(self, hidden_states: mx.array) -> mx.array:
        """Drop the first `num_memory_tokens` positions.

        Parameters
        ----------
        hidden_states : (B, M + T, H)
            Output of the decoder stack.

        Returns
        -------
        (B, T, H)
            Only the positions corresponding to the original input tokens.
        """
        return hidden_states[:, self.num_memory_tokens:, :]
