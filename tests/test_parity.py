"""Numerical parity tests vs the HuggingFace baseline fixtures.

These tests run the MLX implementation through the same fixed prompts
that captured the ground-truth logits in Phase 0 (see
``scripts/00_baseline_hf.py`` and ``tests/fixtures/ground_truth/``).
They are skipped automatically when:

  - the converted MLX model is not present (run the converter once),
  - or the ground-truth fixtures are not present (run the baseline once).

This keeps CI fast on a clean checkout while still letting a developer
re-run the parity check locally after touching any layer.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import mlx.core as mx


REPO = Path(__file__).resolve().parents[1]
MLX_MODEL_DIR = REPO / "hf_cache" / "Hymba-1.5B-Instruct-mlx"
FIXTURES_DIR = REPO / "tests" / "fixtures" / "ground_truth"

CANONICAL_PROMPTS = [
    "Hello,",
    "The capital of France is",
    "Write a haiku about the ocean.",
    "def fibonacci(n):",
    "In one sentence, explain what a state-space model is.",
]


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text)[:40]


def _fixtures_present() -> bool:
    return (FIXTURES_DIR / "baseline.json").exists() and all(
        (FIXTURES_DIR / f"logits_{_slug(p)}.npz").exists() for p in CANONICAL_PROMPTS
    )


def _mlx_model_present() -> bool:
    return (MLX_MODEL_DIR / "weights.safetensors").exists()


pytestmark = pytest.mark.skipif(
    not _fixtures_present(),
    reason=(
        "Ground-truth fixtures not present. Run "
        "`python scripts/00_baseline_hf.py --skip-generation` to capture them."
    ),
)


@pytest.fixture(scope="module")
def model_and_tokenizer():
    """Load the converted MLX model once for all parity tests."""
    if not _mlx_model_present():
        pytest.skip(
            f"MLX model not found at {MLX_MODEL_DIR}. Run the converter once: "
            f"`python -m mlx_hymba.convert --hf-model hf_cache/Hymba-1.5B-Instruct-patched "
            f"--mlx-path {MLX_MODEL_DIR}`"
        )
    from mlx_hymba import load
    model, tokenizer = load(str(MLX_MODEL_DIR))
    return model, tokenizer


@pytest.mark.parametrize("prompt", CANONICAL_PROMPTS)
def test_first_step_logits_match_hf(model_and_tokenizer, prompt: str):
    """The first-step (no cache) logits from MLX should match the HF capture.

    Three checks, in order of strictness:
      1. top-1 token: must match exactly (no tolerance — the chosen token
         should be identical between MLX bf16 and PyTorch fp32 on a
         well-implemented model).
      2. top-5 overlap: at least 4 of 5 top tokens shared.
      3. Bounded numerical drift on the top-1 logit (loose because we
         compare bf16 vs fp32 outputs of a 32-layer model; drift on the
         order of a couple of units is expected).
    """
    model, tokenizer = model_and_tokenizer

    inputs = tokenizer(prompt, return_tensors="np")
    input_ids = mx.array(inputs["input_ids"])

    logits = model(input_ids)
    mx.eval(logits)
    mlx_last = np.array(logits[0, -1].astype(mx.float32))

    fixture = np.load(FIXTURES_DIR / f"logits_{_slug(prompt)}.npz")
    hf_last = fixture["arr_0"][0]  # step-0 logits, shape (vocab,)

    # 1) Top-1 must match.
    mlx_top1, hf_top1 = int(mlx_last.argmax()), int(hf_last.argmax())
    assert mlx_top1 == hf_top1, (
        f"top-1 mismatch: MLX -> ({mlx_top1}, {tokenizer.decode([mlx_top1])!r}) "
        f"vs HF -> ({hf_top1}, {tokenizer.decode([hf_top1])!r})"
    )

    # 2) At least 4/5 of the top-5 tokens overlap.
    mlx_top5 = set(np.argpartition(-mlx_last, 5)[:5].tolist())
    hf_top5 = set(np.argpartition(-hf_last, 5)[:5].tolist())
    overlap = len(mlx_top5 & hf_top5)
    assert overlap >= 4, (
        f"only {overlap}/5 top tokens overlap; mlx={mlx_top5}, hf={hf_top5}"
    )

    # 3) The top-1 logit itself shouldn't drift by more than ~10% relative
    # (bf16 vs fp32, post 32 layers). 1.5 absolute is comfortable for
    # logits whose scale is ~10-15.
    drift_at_top1 = float(abs(mlx_last[mlx_top1] - hf_last[mlx_top1]))
    assert drift_at_top1 < 1.5, (
        f"top-1 logit drift = {drift_at_top1:.3f} (tolerance 1.5; "
        f"MLX={mlx_last[mlx_top1]:.3f}, HF={hf_last[mlx_top1]:.3f})"
    )


def test_top5_tokens_overlap_with_hf(model_and_tokenizer):
    """At least 4 of the top-5 tokens should overlap on the canonical Hello, prompt."""
    model, tokenizer = model_and_tokenizer

    inputs = tokenizer("Hello,", return_tensors="np")
    input_ids = mx.array(inputs["input_ids"])
    mlx_logits = np.array(model(input_ids)[0, -1].astype(mx.float32))

    fixture = np.load(FIXTURES_DIR / "logits_Hello_.npz")
    hf_logits = fixture["arr_0"][0]

    mlx_top5 = set(np.argpartition(-mlx_logits, 5)[:5].tolist())
    hf_top5 = set(np.argpartition(-hf_logits, 5)[:5].tolist())
    overlap = len(mlx_top5 & hf_top5)
    assert overlap >= 4, f"only {overlap}/5 tokens overlap; mlx={mlx_top5}, hf={hf_top5}"
