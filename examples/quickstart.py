#!/usr/bin/env python3
"""Three-line Hymba generation in MLX.

Run with the default HuggingFace repo id (auto-converts on the first call):

    python examples/quickstart.py

Or point at a local already-converted MLX directory:

    python examples/quickstart.py ./Hymba-1.5B-Instruct-mlx-q4

Or any other HF repo id (any future Hymba checkpoint):

    python examples/quickstart.py nvidia/Hymba-1.5B-Base
"""

from __future__ import annotations

import argparse
import sys

from mlx_hymba import load, generate


DEFAULT_MODEL = "nvidia/Hymba-1.5B-Instruct"
PROMPTS = [
    "The capital of France is",
    "Write a haiku about the ocean:\n",
    "Hello, my name is",
]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", nargs="?", default=DEFAULT_MODEL,
                   help=f"HuggingFace repo id or local MLX directory (default: {DEFAULT_MODEL}).")
    p.add_argument("--max-tokens", type=int, default=40)
    p.add_argument("--temperature", type=float, default=0.0,
                   help="0 = greedy, >0 = sampling.")
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--prompt", default=None,
                   help="Custom prompt. If omitted, runs three demo prompts.")
    args = p.parse_args()

    print(f"loading {args.model} ...")
    model, tokenizer = load(args.model)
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
