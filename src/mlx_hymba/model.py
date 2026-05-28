"""Top-level Hymba model in MLX.

Implements:
  - HymbaModel: embeddings + memory-token prepend + decoder loop with
    cross-layer KV-sharing routing + final layernorm + memory-token strip.
  - HymbaForCausalLM: thin wrapper that adds the LM head (tied with the
    input embeddings).

These are the modules the user-facing API in `mlx_hymba.load`,
`mlx_hymba.generate`, and `mlx_hymba.convert` ultimately produce.

Reference: HymbaModel at line 2077 and HymbaForCausalLM at line 2417 of
reference/modeling_hymba.py.

Note on cache + incremental decoding: this initial implementation runs
prefill in one shot (the full prompt at once) and does NOT yet support
the per-token decode loop with a persistent KV+SSM cache — that is
Phase 5 of the roadmap. Generation calls fall back to non-cached
forward passes for now, which is correct but slow.
"""

from __future__ import annotations

from typing import List, Optional

import mlx.core as mx
import mlx.nn as nn

from .config import HymbaConfig
from .layers.decoder import HymbaDecoderLayer
from .layers.hybrid_head import HymbaBlock
from .layers.meta_tokens import MemoryTokens
from .layers.rope import build_rope


def _consumer_to_producer(kv_reuse_group: Optional[List[List[int]]]) -> dict[int, int]:
    """Map each "consumer" layer index to its "producer" layer index.

    HF config stores ``kv_reuse_group`` as a list of lists where the first
    element of each inner list is the producer (computes K/V) and the
    rest are consumers (reuse it). This helper flattens that into a fast
    lookup ``consumer_layer_idx -> producer_layer_idx``.

    Returns an empty dict when no sharing is configured.
    """
    if not kv_reuse_group:
        return {}
    mapping: dict[int, int] = {}
    for group in kv_reuse_group:
        if not group:
            continue
        producer = group[0]
        for consumer in group[1:]:
            mapping[consumer] = producer
    return mapping


def _build_causal_mask(
    query_len: int,
    kv_offset: int,
    dtype: mx.Dtype,
) -> Optional[mx.array]:
    """Additive causal mask of shape ``(query_len, kv_offset + query_len)``.

    Returns ``None`` when MLX's SDPA fast-path can handle the case
    without an explicit mask (``query_len <= 1`` or ``kv_offset == 0``).
    Otherwise builds an explicit causal-with-offset mask.
    """
    if query_len <= 1:
        return None
    if kv_offset == 0:
        return None  # caller uses SDPA's "causal" fast path
    kv_len = kv_offset + query_len
    q_idx = mx.arange(query_len)[:, None]
    k_idx = mx.arange(kv_len)[None, :]
    is_future = k_idx > (q_idx + kv_offset)
    return mx.where(is_future, mx.array(-mx.inf, dtype=dtype), mx.array(0.0, dtype=dtype))


def _build_sliding_window_mask(
    query_len: int,
    kv_offset: int,
    sliding_window: int,
    dtype: mx.Dtype,
) -> Optional[mx.array]:
    """Additive sliding-window mask of shape ``(query_len, kv_offset + query_len)``.

    A query at absolute position ``kv_offset + q`` may attend to keys
    whose absolute position lies in ``[abs_q - sliding_window + 1, abs_q]``.
    Anything older or in the future is masked out with ``-inf``.

    Returns ``None`` when no explicit mask is required:
      - ``query_len <= 1`` (single decode step): the SWA cache already
        truncated K/V to the last ``sliding_window`` positions, and a
        single new query can attend to all of them without any "future"
        position to mask. No mask needed.
      - ``kv_offset == 0`` and ``query_len <= sliding_window``: the
        SDPA fast path with mask="causal" handles this regime.
    """
    if query_len <= 1:
        return None
    if kv_offset == 0 and query_len <= sliding_window:
        return None
    kv_len = kv_offset + query_len
    q_idx = mx.arange(query_len)[:, None]
    k_idx = mx.arange(kv_len)[None, :]
    abs_q = q_idx + kv_offset
    too_future = k_idx > abs_q
    too_old = k_idx < (abs_q - sliding_window + 1)
    return mx.where(
        too_future | too_old,
        mx.array(-mx.inf, dtype=dtype),
        mx.array(0.0, dtype=dtype),
    )


class HymbaBackbone(nn.Module):
    """Decoder stack with Hymba's memory tokens and cross-layer KV sharing.

    This is the body of the model — embeddings + memory tokens + 32
    HymbaDecoderLayers + final layernorm. The top-level ``HymbaModel``
    wraps this with the LM head and the user-facing API.
    """

    def __init__(self, config: HymbaConfig):
        super().__init__()
        self.config = config

        # Derived per-head dims (config stores -1 to mean "derive").
        self.kq_head_dim = (
            config.kq_head_dim if config.kq_head_dim > 0
            else config.hidden_size // config.num_attention_heads
        )

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        if config.num_memory_tokens > 0:
            self.memory_tokens = MemoryTokens(
                num_memory_tokens=config.num_memory_tokens,
                hidden_size=config.hidden_size,
            )
        else:
            self.memory_tokens = None

        # One shared rotary embedding used by every layer.
        self.rope = build_rope(
            head_dim=self.kq_head_dim,
            max_position_embeddings=config.max_position_embeddings,
            orig_max_position_embeddings=config.orig_max_position_embeddings,
            base=config.rope_theta,
            rope_type=config.rope_type,
        )

        # Compute the consumer→producer routing once.
        self._consumer_to_producer = _consumer_to_producer(config.kv_reuse_group)

        # Build the layers. A layer is a consumer if its index appears in
        # the mapping above; otherwise it owns its K, V projections.
        global_attn_set = set(config.global_attn_idx or [])
        self.layers: list[HymbaDecoderLayer] = []
        for i in range(config.num_hidden_layers):
            reuse_kv = i in self._consumer_to_producer
            # Global-attention layers see the whole context; SWA layers
            # cap at `sliding_window`. We pass that to the block so the
            # attention head can truncate its KV cache rotationally.
            layer_sliding_window = (
                None if i in global_attn_set or config.sliding_window is None
                else config.sliding_window
            )
            block = HymbaBlock(
                hidden_size=config.hidden_size,
                intermediate_size=int(config.mamba_expand * config.hidden_size),
                num_attention_heads=config.num_attention_heads,
                num_key_value_heads=config.num_key_value_heads,
                kq_head_dim=self.kq_head_dim,
                v_head_dim=config.v_head_dim,
                rope=self.rope,
                dt_rank=config.mamba_dt_rank,
                ssm_state_size=config.mamba_d_state,
                conv_kernel_size=config.mamba_d_conv,
                reuse_kv=reuse_kv,
                conv_bias=config.mamba_conv_bias,
                use_in_proj_bias=config.mamba_proj_bias,
                rms_norm_eps=config.rms_norm_eps,
                sliding_window=layer_sliding_window,
            )
            layer = HymbaDecoderLayer(
                hidden_size=config.hidden_size,
                mlp_intermediate_size=config.intermediate_size,
                block=block,
                rms_norm_eps=config.rms_norm_eps,
            )
            self.layers.append(layer)

        self.final_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(self, input_ids: mx.array, cache=None) -> mx.array:
        """Forward pass — prefill or decode depending on whether a cache is given.

        Parameters
        ----------
        input_ids : (B, T)
            Token ids. For incremental decoding pass a single new token
            (T=1) together with a primed ``cache``.
        cache : HymbaCache, optional
            If provided, layers use and update the cache (KV append for
            attention, conv/SSM state update for Mamba). Pass an empty
            cache for prefill; the same cache for subsequent decode steps.

        Returns
        -------
        hidden_states : (B, T, H)
            Last hidden states for the *input* positions (memory-token
            outputs are stripped before returning, but only on prefill
            since decode steps don't re-prepend them).
        """
        is_decode = cache is not None and cache.kv_offset > 0

        h = self.embed_tokens(input_ids)                            # (B, T, H)

        # Prepend memory tokens only on prefill (first call). Decode reuses
        # the cached state and feeds the new token straight in.
        if self.memory_tokens is not None and not is_decode:
            h = self.memory_tokens.prepend(h)                       # (B, M + T, H)

        seq_len = h.shape[1]
        rope_offset = cache.kv_offset if cache is not None else 0

        # Build the causal mask once. Three regimes:
        #   - Pure prefill (cache empty, seq_len > 1): pass mask=None and
        #     let SDPA's "causal" fast path handle it.
        #   - Incremental decode (cache primed, seq_len == 1): no mask
        #     needed at all; the new token can attend to everything cached.
        #   - Chunked prefill (cache primed, seq_len > 1): need an explicit
        #     mask that lets each new query attend to the full cache plus
        #     its own past, but mask each new query from future new tokens.
        causal_mask = _build_causal_mask(seq_len, rope_offset, h.dtype)
        sliding_mask = None
        if self.config.sliding_window is not None and (
            rope_offset + seq_len > self.config.sliding_window
        ):
            sliding_mask = _build_sliding_window_mask(
                seq_len, rope_offset, self.config.sliding_window, h.dtype,
            )

        global_attn_set = set(self.config.global_attn_idx or [])
        produced_kv: dict[int, tuple[mx.array, mx.array]] = {}

        for i, layer in enumerate(self.layers):
            if sliding_mask is not None and i not in global_attn_set:
                mask = sliding_mask
            else:
                mask = causal_mask

            kv_last_layer = None
            if i in self._consumer_to_producer:
                producer_idx = self._consumer_to_producer[i]
                kv_last_layer = produced_kv.get(producer_idx)
                if kv_last_layer is None:
                    raise RuntimeError(
                        f"Layer {i} expects K/V from producer layer {producer_idx} "
                        f"but the producer has not run yet (check kv_reuse_group order)."
                    )

            layer_cache = cache[i] if cache is not None else None
            h, kv = layer(
                h,
                attention_mask=mask,
                kv_last_layer=kv_last_layer,
                rope_offset=rope_offset,
                cache=layer_cache,
            )

            if i not in self._consumer_to_producer:
                produced_kv[i] = kv

        h = self.final_layernorm(h)

        # Strip memory-token outputs only on prefill (decode never prepended).
        if self.memory_tokens is not None and not is_decode:
            h = self.memory_tokens.strip(h)                         # (B, T, H)

        if cache is not None:
            cache.seen_tokens += int(input_ids.shape[-1])

        return h


class HymbaModel(nn.Module):
    """Top-level Hymba causal language model.

    This is the class users instantiate. It wraps a decoder stack
    (``HymbaBackbone``) and the language-model head, with the
    embeddings tied by default (matching the upstream config).

    Use ``HymbaModel.from_pretrained(repo_or_path)`` to load weights
    in a single call (will auto-download + 4-bit convert if given a
    HuggingFace repo id; will read directly if given a local
    MLX directory).

    Example
    -------
    >>> from mlx_hymba import HymbaModel
    >>> model = HymbaModel.from_pretrained("nvidia/Hymba-1.5B-Instruct")
    >>> print(model.generate("The capital of France is", max_tokens=20))
    """

    def __init__(self, config: HymbaConfig):
        super().__init__()
        self.config = config
        # Kept named `self.model` (not `self.backbone`) so the HF weight
        # paths like `model.layers.i...` map verbatim — no extra remap.
        self.model = HymbaBackbone(config)

        if config.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Filled in by `from_pretrained`; used by the `.generate(prompt, ...)`
        # convenience method so the user doesn't have to manage the tokenizer.
        self._tokenizer = None

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def __call__(self, input_ids: mx.array, cache=None) -> mx.array:
        """Return logits of shape (B, T, vocab_size)."""
        h = self.model(input_ids, cache=cache)
        if self.lm_head is None:
            # Tied: project through the embedding matrix transpose.
            return h @ self.model.embed_tokens.weight.T
        return self.lm_head(h)

    # ------------------------------------------------------------------
    # Convenience: from_pretrained + generate
    # ------------------------------------------------------------------
    @classmethod
    def from_pretrained(cls, path_or_repo: str, **load_kwargs) -> "HymbaModel":
        """Load a Hymba model from a local MLX directory or HF repo id.

        Parameters
        ----------
        path_or_repo : str
            Either an MLX directory (as produced by ``mlx_hymba.convert``)
            or a HuggingFace repo id like ``"nvidia/Hymba-1.5B-Instruct"``.
        **load_kwargs
            Forwarded to ``mlx_hymba.load`` (e.g. ``quantize="q4"``,
            ``cache_dir=...``).

        Returns
        -------
        HymbaModel
            Ready for ``.generate(prompt, ...)`` calls. The tokenizer
            travels with the model as ``model.tokenizer``.
        """
        # Lazy import to keep the model module light.
        from .loader import load as _load
        model, tokenizer = _load(path_or_repo, **load_kwargs)
        model._tokenizer = tokenizer
        return model

    @property
    def tokenizer(self):
        """The HuggingFace tokenizer attached by ``from_pretrained``."""
        return self._tokenizer

    def generate(self, prompt: str, max_tokens: int = 64, **gen_kwargs) -> str:
        """Generate text from a prompt. Requires a tokenizer (set by ``from_pretrained``).

        Parameters
        ----------
        prompt : str
            Input text.
        max_tokens : int
            Maximum new tokens to generate.
        **gen_kwargs
            Forwarded to ``mlx_hymba.generate`` (``temperature``,
            ``top_p``, ``stop_at_eos``, ``cache``, ``return_cache``,
            ``verbose``, ...).

        Returns
        -------
        str | tuple[str, HymbaCache]
            Generated text (or ``(text, cache)`` if ``return_cache=True``).
        """
        if self._tokenizer is None:
            raise RuntimeError(
                "No tokenizer attached. Use HymbaModel.from_pretrained(...) "
                "or set model._tokenizer manually before calling .generate()."
            )
        from .generation import generate as _gen
        return _gen(self, self._tokenizer, prompt, max_tokens=max_tokens, **gen_kwargs)


# Back-compat alias for any code (or tests) that imported the old name.
HymbaForCausalLM = HymbaModel
