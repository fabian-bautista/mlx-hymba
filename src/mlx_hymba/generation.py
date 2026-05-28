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


def generate(
    model,
    tokenizer,
    prompt: str,
    max_tokens: int = 64,
    temperature: float = 0.0,
    top_p: float = 1.0,
    stop_at_eos: bool = True,
    verbose: bool = False,
) -> str:
    """Greedy / sampling text generation with cached prefill + decode.

    Parameters
    ----------
    model : HymbaForCausalLM
        The MLX model (as returned by ``mlx_hymba.load``).
    tokenizer : transformers tokenizer
        Used to encode the prompt and decode the output.
    prompt : str
        Input text.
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

    Returns
    -------
    str
        The full generated text including the prompt.
    """
    eos_id = getattr(tokenizer, "eos_token_id", None)
    inputs = tokenizer(prompt, return_tensors="np")
    input_ids = mx.array(inputs["input_ids"])
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"only batch_size=1 is supported, got {input_ids.shape}")

    cache = HymbaCache(num_layers=model.config.num_hidden_layers)

    # ---- Prefill ----
    t0 = time.perf_counter()
    logits = model(input_ids, cache=cache)
    mx.eval(logits)
    prefill_secs = time.perf_counter() - t0

    next_tok = _sample(logits[:, -1, :], temperature, top_p)        # (B,)
    generated = [int(next_tok.item())]

    # ---- Decode loop ----
    t0 = time.perf_counter()
    for _ in range(max_tokens - 1):
        if stop_at_eos and eos_id is not None and generated[-1] == eos_id:
            break
        step_logits = model(next_tok[:, None], cache=cache)
        next_tok = _sample(step_logits[:, -1, :], temperature, top_p)
        mx.eval(next_tok)
        generated.append(int(next_tok.item()))
    decode_secs = time.perf_counter() - t0

    output = tokenizer.decode(
        list(inputs["input_ids"][0]) + generated,
        skip_special_tokens=False,
    )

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

    return output
