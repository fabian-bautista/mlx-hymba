#!/usr/bin/env python3
"""Minimal end-to-end example: load and generate.

Run after you have converted a model with `python -m mlx_hymba.convert`:

    python examples/quickstart.py ./Hymba-1.5B-Instruct-mlx-q4
"""

from __future__ import annotations

import argparse
import sys

from mlx_hymba import load, generate


PROMPTS = [
    "The capital of France is",
    "Write a haiku about the ocean:\n",
    "Hello, my name is",
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_path", help="Path to an MLX-format Hymba model directory.")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.0,
                   help="0 = greedy, >0 = sampling.")
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--prompt", default=None,
                   help="Custom prompt. If omitted, runs three demo prompts.")
    args = p.parse_args()

    print(f"loading {args.model_path} ...")
    model, tokenizer = load(args.model_path)
    print(f"loaded ({type(model).__name__})\n")

    prompts = [args.prompt] if args.prompt else PROMPTS
    for prompt in prompts:
        print("=" * 72)
        print(f"prompt: {prompt!r}")
        out = generate(
            model, tokenizer, prompt=prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            verbose=True,
        )
        print(out)
        print()


if __name__ == "__main__":
    sys.exit(main())
