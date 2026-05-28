#!/usr/bin/env python3
"""Stress-test mlx-hymba with long contexts.

Measures, for several context lengths:
  - prefill latency + tokens/sec
  - decode tokens/sec (cached, after prefill)
  - peak RAM
  - whether the output stays coherent

Usage:
    python examples/long_context.py
    python examples/long_context.py --max-len 4096
"""

from __future__ import annotations

import argparse
import resource
import time

from mlx_hymba import HymbaModel


def make_filler(token_target: int, tokenizer) -> str:
    """Build a synthetic prompt of approximately `token_target` tokens.

    We repeat a benign paragraph and tack on an instruction at the end so
    we can grade whether the model still attends to the most recent
    instruction at the very end of a long context.
    """
    paragraph = (
        "El pliego de condiciones de la presente licitación establece los "
        "requisitos técnicos, jurídicos, financieros y de experiencia que "
        "deberán acreditar los proponentes interesados en presentar oferta. "
        "Se deja constancia que la entidad contratante se reserva el derecho "
        "a declarar desierto el proceso cuando ningún proponente cumpla con "
        "los requisitos habilitantes. "
    )
    instruction_tail = (
        "\n\nPregunta final: en una sola frase corta, ¿de qué se trata todo "
        "el texto anterior? Respuesta:"
    )

    tail_tokens = len(tokenizer.encode(instruction_tail))
    target = max(token_target - tail_tokens - 16, 16)

    # Add paragraphs until we approach target
    text = ""
    while len(tokenizer.encode(text)) < target:
        text += paragraph
    return text + instruction_tail


def peak_memory_mb() -> float:
    """Process peak RSS in MB."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # On macOS ru_maxrss is in bytes; on Linux it's in KB. We're on macOS here.
    return usage / 1024 / 1024


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="nvidia/Hymba-1.5B-Instruct")
    p.add_argument("--max-len", type=int, default=2048,
                   help="largest context length to test, in tokens")
    args = p.parse_args()

    print(f"Loading {args.model} ...")
    t0 = time.perf_counter()
    model = HymbaModel.from_pretrained(args.model)
    print(f"  loaded in {time.perf_counter() - t0:.1f}s ({type(model).__name__})\n")
    tok = model.tokenizer

    lengths = [256, 512, 1024]
    if args.max_len >= 2048:
        lengths.append(2048)
    if args.max_len >= 4096:
        lengths.append(4096)
    if args.max_len >= 8192:
        lengths.append(8192)
    lengths = [n for n in lengths if n <= args.max_len]

    print(f"Context-length sweep up to {max(lengths)} tokens.\n")
    print(f"{'tokens':>8} | {'prefill (s)':>12} | {'prefill tok/s':>14} | {'decode tok/s':>13} | {'peak RAM (MB)':>13}")
    print("-" * 80)

    for n in lengths:
        prompt = make_filler(n, tok)
        actual_tokens = len(tok.encode(prompt))

        # Warm-up generates a single token to exclude one-time JIT compile costs.
        _ = model.generate(prompt, max_tokens=1)

        t0 = time.perf_counter()
        out, cache = model.generate(prompt, max_tokens=40, return_cache=True, verbose=False)
        dt = time.perf_counter() - t0

        # Re-derive prefill time by measuring a 1-token generation on the same prompt.
        t0 = time.perf_counter()
        _ = model.generate(prompt, max_tokens=1)
        prefill_only = time.perf_counter() - t0
        decode_only = max(dt - prefill_only, 1e-6)

        print(f"{actual_tokens:>8} | "
              f"{prefill_only:>12.2f} | "
              f"{actual_tokens/prefill_only:>14.1f} | "
              f"{39 / decode_only:>13.1f} | "
              f"{peak_memory_mb():>13.1f}")

        last_line = out.strip().splitlines()[-1][:160]
        print(f"          last line of generation: {last_line!r}\n")


if __name__ == "__main__":
    main()
