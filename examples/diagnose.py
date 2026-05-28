#!/usr/bin/env python3
"""Forensic diagnostic for mlx-hymba: figure out WHY a long-prompt
generation degenerates.

Runs prefill on a given prompt (optionally pulled from a PDF), then
introspects the model's internal state:

  - hidden state magnitudes per layer (mean, std, max abs, NaN/Inf counts)
  - final logits distribution (entropy, top-10 tokens with probs)
  - first N decoded tokens with their per-step entropy and top-3

The goal is to spot the failure mode:
  - logits go flat (entropy huge)         -> model "doesn't know what to write"
  - logits collapse on one token (entropy ~0) -> stuck repeating
  - hidden states blow up (max abs > 100) -> numerical instability (often Q4 + SSM)
  - NaN/Inf appearing in some layer       -> hard numerical break

Usage:
    python examples/diagnose.py \
        --model hf_cache/Hymba-1.5B-Instruct-mlx-q4 \
        --pdf "path/to/RUP MAY 5 2026.pdf" \
        --question "ayudame a extraer toda la informacion de este pdf en un json"

Or pass plain text instead of a PDF:
    python examples/diagnose.py --model ... --text-file some_prompt.txt
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_hymba import HymbaModel
from mlx_hymba.cache import HymbaCache


def read_pdf(path: Path) -> str:
    try:
        import pypdf
    except ImportError:
        print("Install pypdf first:  pip install pypdf", file=sys.stderr)
        sys.exit(2)
    reader = pypdf.PdfReader(str(path))
    return "\n\n".join((p.extract_text() or "") for p in reader.pages).strip()


def stats(x: mx.array) -> dict:
    """Numerical health of a tensor."""
    arr = np.array(x.astype(mx.float32))
    return {
        "shape": tuple(arr.shape),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "max_abs": float(np.max(np.abs(arr))),
        "nan": int(np.isnan(arr).sum()),
        "inf": int(np.isinf(arr).sum()),
    }


def entropy_bits(probs: np.ndarray, eps: float = 1e-12) -> float:
    """Shannon entropy of a probability distribution, in bits."""
    p = probs.clip(eps, 1.0)
    return float(-(p * np.log2(p)).sum())


def topk(probs: np.ndarray, k: int, tokenizer) -> list[tuple[int, float, str]]:
    idx = np.argpartition(-probs, k)[:k]
    idx = idx[np.argsort(-probs[idx])]
    return [(int(i), float(probs[i]), tokenizer.decode([int(i)])) for i in idx]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="MLX model directory.")
    p.add_argument("--pdf", help="PDF file to feed as the document (optional).")
    p.add_argument("--text-file", help="Plain-text file to use as document (optional).")
    p.add_argument("--question", default="Resume el documento en una frase.",
                   help="Final user instruction added after the document.")
    p.add_argument("--max-input-tokens", type=int, default=6000)
    p.add_argument("--n-decode-steps", type=int, default=8,
                   help="Number of decode steps to introspect after prefill.")
    p.add_argument("--system",
                   default=("You are a concise assistant. Answer the user's question "
                            "directly and stop."),
                   help="System prompt prepended via the chat template.")
    args = p.parse_args()

    # Load doc text
    if args.pdf:
        doc_text = read_pdf(Path(args.pdf))
        print(f"[doc] read PDF: {len(doc_text):,} characters")
    elif args.text_file:
        doc_text = Path(args.text_file).read_text(encoding="utf-8", errors="replace")
        print(f"[doc] read text file: {len(doc_text):,} characters")
    else:
        doc_text = ""
        print("[doc] no document; question only")

    # Load model + tokenizer
    print(f"[load] {args.model}")
    model = HymbaModel.from_pretrained(args.model)
    tok = model.tokenizer

    # Build prompt with chat template
    user_content = (
        f"{args.question}\n\n=== DOCUMENT ===\n{doc_text}\n=== END ==="
        if doc_text else args.question
    )
    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": user_content})

    prompt_text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    full_ids = tok.encode(prompt_text)
    if len(full_ids) > args.max_input_tokens:
        print(f"[trim] prompt is {len(full_ids):,} tokens; truncating to {args.max_input_tokens:,}")
        full_ids = full_ids[: args.max_input_tokens]
    print(f"[prompt] {len(full_ids):,} input tokens")

    input_ids = mx.array([full_ids])

    # ---- Prefill with hooks: capture layer outputs ----
    # We don't have a hook API, so we manually walk the model.
    print("\n=== Per-layer hidden-state health during prefill ===")
    print(f"{'layer':>5} | {'mean':>9} | {'std':>9} | {'max|x|':>10} | NaN | Inf")
    print("-" * 60)

    cache = HymbaCache(num_layers=model.config.num_hidden_layers)
    backbone = model.model  # the HymbaBackbone

    h = backbone.embed_tokens(input_ids)
    if backbone.memory_tokens is not None:
        h = backbone.memory_tokens.prepend(h)
    mx.eval(h)
    s = stats(h)
    print(f"{'emb':>5} | {s['mean']:>+9.4f} | {s['std']:>9.4f} | {s['max_abs']:>10.4f} | {s['nan']:>3d} | {s['inf']:>3d}")

    # Reuse the model's mask-building + KV-sharing loop manually, copying
    # the logic from HymbaBackbone.__call__ but printing stats each layer.
    from mlx_hymba.model import _build_causal_mask, _build_sliding_window_mask

    seq_len = h.shape[1]
    causal_mask = _build_causal_mask(seq_len, 0, h.dtype)
    sliding_mask = None
    if backbone.config.sliding_window is not None and seq_len > backbone.config.sliding_window:
        sliding_mask = _build_sliding_window_mask(
            seq_len, 0, backbone.config.sliding_window, h.dtype,
        )
    global_attn_set = set(backbone.config.global_attn_idx or [])
    produced_kv = {}

    bad_layer = None
    for i, layer in enumerate(backbone.layers):
        if sliding_mask is not None and i not in global_attn_set:
            mask = sliding_mask
        else:
            mask = causal_mask
        kv_last_layer = None
        if i in backbone._consumer_to_producer:
            kv_last_layer = produced_kv.get(backbone._consumer_to_producer[i])
        h, kv = layer(h, attention_mask=mask, kv_last_layer=kv_last_layer,
                      rope_offset=0, cache=cache[i])
        mx.eval(h)
        s = stats(h)
        flag = ""
        if s["nan"] or s["inf"]:
            flag = "  <-- NaN/Inf"
            bad_layer = bad_layer or i
        elif s["max_abs"] > 1e4:
            flag = "  <-- huge magnitude"
            bad_layer = bad_layer or i
        attn_kind = "global" if i in global_attn_set else "swa"
        kv_role = "consumer" if i in backbone._consumer_to_producer else "producer"
        tag = f"{attn_kind:6s} {kv_role:8s}"
        print(f"{i:>5} | {s['mean']:>+9.4f} | {s['std']:>9.4f} | {s['max_abs']:>10.4f} | {s['nan']:>3d} | {s['inf']:>3d}  {tag}{flag}")
        if i not in backbone._consumer_to_producer:
            produced_kv[i] = kv

    h = backbone.final_layernorm(h)
    if backbone.memory_tokens is not None:
        h = backbone.memory_tokens.strip(h)
    cache.seen_tokens = input_ids.shape[-1]

    # Logits at the final position
    if model.lm_head is None:
        logits = h @ backbone.embed_tokens.weight.T
    else:
        logits = model.lm_head(h)
    last = np.array(logits[0, -1].astype(mx.float32))
    probs = np.exp(last - last.max()); probs /= probs.sum()

    print(f"\n=== Final-position logits health ===")
    print(f"  logit range : [{last.min():+8.3f}, {last.max():+8.3f}]   (NaN={int(np.isnan(last).sum())}, Inf={int(np.isinf(last).sum())})")
    print(f"  entropy     : {entropy_bits(probs):6.2f} bits   "
          f"(uniform over vocab={int(math.log2(len(last)))}, peaky <<{int(math.log2(len(last)))})")
    print(f"  top-1 prob  : {probs.max():.4f}")
    print(f"\n  top-10 next tokens:")
    for tid, prob, decoded in topk(probs, 10, tok):
        print(f"    {tid:>6}  p={prob:.4f}  {decoded!r}")

    # Decode a few steps and report entropy each step
    print(f"\n=== {args.n_decode_steps} decode steps, per-step distribution ===")
    print(f"{'step':>4} | {'entropy':>8} | {'top-1 p':>8} | top-3 tokens")
    print("-" * 70)
    next_tok = mx.array([int(last.argmax())])
    for step in range(args.n_decode_steps):
        step_logits = model(next_tok[:, None], cache=cache)
        mx.eval(step_logits)
        l = np.array(step_logits[0, -1].astype(mx.float32))
        p = np.exp(l - l.max()); p /= p.sum()
        top3 = topk(p, 3, tok)
        top3_str = "  ".join(f"{tid}({prob:.2f})={decoded!r}" for tid, prob, decoded in top3)
        print(f"{step:>4} | {entropy_bits(p):>8.2f} | {p.max():>8.4f} | {top3_str}")
        next_tok = mx.array([int(l.argmax())])

    if bad_layer is not None:
        print(f"\n[!] First numerically suspicious layer: {bad_layer}. "
              f"That's where things start to break.")
    else:
        print("\n[ok] No NaN/Inf or huge-magnitude layers detected.")


if __name__ == "__main__":
    main()
