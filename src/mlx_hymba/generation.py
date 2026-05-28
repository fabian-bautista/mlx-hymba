"""Text generation for Hymba in MLX — greedy / temperature / top-p sampling.

The function mirrors `mlx_lm.generate`'s ergonomics:

    from mlx_hymba import load, generate
    model, tokenizer = load("./Hymba-1.5B-Instruct-mlx")
    text = generate(model, tokenizer, prompt="Hello,", max_tokens=64)

Internally it does the usual two-phase loop:
  1. **Prefill**: feed the entire prompt at once. This builds the
     attention KV cache + Mamba conv/SSM state for every layer.
  2. **Decode**: feed one token at a time. Each step uses the cached
     state (O(1) Mamba step + KV concat for attention) — far faster
     than re-running the full forward.
"""

from __future__ import annotations

import time
from typing import Optional

import mlx.core as mx

from .cache import HymbaCache


def _sample(logits: mx.array, temperature: float, top_p: float) -> mx.array:
    """Return next-token id given last-step logits of shape (B, vocab).

    Greedy when ``temperature == 0``; else temperature scaling + optional
    nucleus (top-p) sampling.
    """
    if temperature <= 0.0:
        return mx.argmax(logits, axis=-1)

    logits = logits / temperature

    if top_p >= 1.0:
        # Plain softmax sampling.
        probs = mx.softmax(logits, axis=-1)
        return mx.random.categorical(mx.log(probs))

    # Nucleus sampling: keep the smallest set of tokens whose cumulative
    # probability exceeds top_p, zero out the rest, renormalize.
    sorted_idx = mx.argsort(-logits, axis=-1)               # (B, V)
    sorted_logits = mx.take_along_axis(logits, sorted_idx, axis=-1)
    sorted_probs = mx.softmax(sorted_logits, axis=-1)
    cum = mx.cumsum(sorted_probs, axis=-1)
    keep = cum <= top_p
    # Always keep at least the highest-probability token.
    keep = mx.concatenate([mx.ones_like(keep[..., :1]), keep[..., 1:]], axis=-1)
    sorted_probs = mx.where(keep, sorted_probs, mx.zeros_like(sorted_probs))
    sorted_probs = sorted_probs / mx.sum(sorted_probs, axis=-1, keepdims=True)
    pick = mx.random.categorical(mx.log(sorted_probs + 1e-12))
    # Map back from sorted index to original vocab index.
    return mx.take_along_axis(sorted_idx, pick[..., None], axis=-1).squeeze(-1)


def _chunked_prefill(model, input_ids: mx.array, cache, chunk_size: int):
    """Run prefill in chunks of `chunk_size` tokens to keep peak attention
    memory bounded at O(chunk_size * cache_len) rather than O(L^2).

    The cache concatenates K/V from previous chunks, so the model sees
    the full prefix when computing attention for each new chunk. The
    Mamba conv/SSM state also stitches across chunks correctly because
    its prefill path primes the cache at the end of each call.
    """
    last_logits = None
    seq_len = input_ids.shape[1]
    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        chunk = input_ids[:, start:end]
        last_logits = model(chunk, cache=cache)
        mx.eval(last_logits)
    return last_logits


def generate(
    model,
    tokenizer,
    prompt: str,
    max_tokens: int = 64,
    temperature: float = 0.0,
    top_p: float = 1.0,
    stop_at_eos: bool = True,
    verbose: bool = False,
    cache: Optional["HymbaCache"] = None,
    return_cache: bool = False,
    chunk_size: Optional[int] = None,
    stop_strings: Optional[list[str]] = None,
):
    """Greedy / sampling text generation with cached prefill + decode.

    Parameters
    ----------
    model : HymbaForCausalLM
        The MLX model (as returned by ``mlx_hymba.load``).
    tokenizer : transformers tokenizer
        Used to encode the prompt and decode the output.
    prompt : str
        Input text. In a multi-turn chat, pass only the NEW user message
        when ``cache`` is provided — the model already remembers the past.
    max_tokens : int
        Maximum number of *new* tokens to generate.
    temperature : float
        0.0 = greedy. >0 enables sampling.
    top_p : float
        Nucleus sampling cumulative probability. Ignored when greedy.
    stop_at_eos : bool
        If True, stop early when the EOS token is produced.
    verbose : bool
        If True, print a small timing summary at the end.
    cache : HymbaCache, optional
        Pass a primed cache from a previous call to continue a
        conversation without reprocessing the past. If ``None``, a fresh
        cache is created (single-turn / first turn).
    return_cache : bool
        If True, return a tuple ``(text, cache)`` so the caller can pass
        the cache back in the next call. The cache carries memory tokens
        + every layer's KV / Mamba state.
    chunk_size : int, optional
        If set, the prefill processes the prompt in chunks of this many
        tokens instead of one big forward. Bounds peak attention memory
        at O(chunk_size * cache_len) so long prompts (>2K tokens) fit
        without growing memory quadratically. Try 512 or 1024.

    Returns
    -------
    str | tuple[str, HymbaCache]
        Generated text (always includes the original ``prompt`` text on
        the first turn; for follow-up turns only the new turn is
        emitted). When ``return_cache=True`` a tuple is returned.

    Examples
    --------
    Single-turn:
        >>> text = generate(model, tok, "Hello,", max_tokens=64)

    Multi-turn (no reprocessing of prior turns):
        >>> reply1, cache = generate(model, tok, "Hello!", max_tokens=64, return_cache=True)
        >>> reply2, cache = generate(model, tok, "\\nWho are you?", max_tokens=64,
        ...                          cache=cache, return_cache=True)
    """
    eos_id = getattr(tokenizer, "eos_token_id", None)

    # ---- Tokenization + optional batching ----
    # Accept either a single prompt (str) or a list of prompts. When given
    # a list, we batch them through a single model call as long as every
    # prompt has the same tokenized length. If lengths differ, we fall
    # back to sequential single-prompt calls (correctness over speed)
    # and re-pack the outputs in the same order.
    multi_prompt = not isinstance(prompt, str)
    if multi_prompt:
        prompts_list = list(prompt)
        per_prompt_tok = [tokenizer(p, return_tensors="np")["input_ids"][0] for p in prompts_list]
        lengths = {len(t) for t in per_prompt_tok}
        if len(lengths) != 1:
            # Sequential fallback for ragged batches. Recurses with
            # individual prompts; cache+return_cache work per-call.
            results = [
                generate(
                    model, tokenizer, p,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop_at_eos=stop_at_eos,
                    verbose=verbose,
                    cache=None,           # fresh cache per item; sharing across ragged prompts isn't safe
                    return_cache=False,
                    chunk_size=chunk_size,
                )
                for p in prompts_list
            ]
            return results
        import numpy as np
        input_ids = mx.array(np.stack(per_prompt_tok, axis=0))
    else:
        inputs = tokenizer(prompt, return_tensors="np")
        input_ids = mx.array(inputs["input_ids"])
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError(f"unexpected input shape {input_ids.shape}")

    if cache is None:
        cache = HymbaCache(num_layers=model.config.num_hidden_layers)

    # ---- Prefill ----
    t0 = time.perf_counter()
    if chunk_size is not None and input_ids.shape[1] > chunk_size:
        logits = _chunked_prefill(model, input_ids, cache, chunk_size)
    else:
        logits = model(input_ids, cache=cache)
        mx.eval(logits)
    prefill_secs = time.perf_counter() - t0

    next_tok = _sample(logits[:, -1, :], temperature, top_p)        # (B,)
    batch_size = int(input_ids.shape[0])
    generated_rows: list[list[int]] = [[int(next_tok[i].item())] for i in range(batch_size)]

    # ---- Decode loop ----
    # In batched mode we don't honor `stop_at_eos` for early-exit (would
    # require per-row tracking + masking). All rows run for the same
    # number of steps; rows that emitted EOS just keep generating (the
    # caller can truncate at EOS in post-processing if desired).
    # Stop-strings only apply in single-prompt mode for the same reason
    # (per-row early stop would require masking the cache).
    stop_strings = stop_strings or []
    t0 = time.perf_counter()
    for step_i in range(max_tokens - 1):
        if not multi_prompt and stop_at_eos and eos_id is not None and generated_rows[0][-1] == eos_id:
            break
        # Stop-string check: decode the running output every few tokens
        # (cheaper than every step) and bail out as soon as any of the
        # configured stop strings appears.
        if not multi_prompt and stop_strings and step_i > 0 and step_i % 4 == 0:
            partial = tokenizer.decode(generated_rows[0], skip_special_tokens=False)
            if any(s in partial for s in stop_strings):
                break
        step_logits = model(next_tok[:, None], cache=cache)
        next_tok = _sample(step_logits[:, -1, :], temperature, top_p)
        mx.eval(next_tok)
        for i in range(batch_size):
            generated_rows[i].append(int(next_tok[i].item()))
    decode_secs = time.perf_counter() - t0

    # Final stop-string trim: even with the in-loop check we may have
    # generated a few extra tokens since the last decode call. Truncate
    # the output at the first stop string occurrence.
    if not multi_prompt and stop_strings:
        partial = tokenizer.decode(generated_rows[0], skip_special_tokens=False)
        first_stop = min(
            (partial.index(s) for s in stop_strings if s in partial),
            default=None,
        )
        if first_stop is not None:
            trimmed = partial[:first_stop]
            generated_rows[0] = tokenizer.encode(trimmed, add_special_tokens=False)

    # Decode each row.
    outputs = [
        tokenizer.decode(
            list(input_ids[row].tolist()) + generated_rows[row],
            skip_special_tokens=False,
        )
        for row in range(batch_size)
    ]
    output = outputs if multi_prompt else outputs[0]

    if verbose:
        n_decoded = len(generated)
        prefill_tok_s = input_ids.shape[1] / prefill_secs if prefill_secs > 0 else float("inf")
        decode_tok_s = (n_decoded - 1) / decode_secs if decode_secs > 0 and n_decoded > 1 else 0
        print(
            f"[generate] prefill: {input_ids.shape[1]} tokens in {prefill_secs:.2f}s "
            f"({prefill_tok_s:.1f} tok/s) | "
            f"decode: {n_decoded - 1} new tokens in {decode_secs:.2f}s "
            f"({decode_tok_s:.1f} tok/s)"
        )

    if return_cache:
        return output, cache
    return output
