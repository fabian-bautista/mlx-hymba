# Roadmap

This document is the source of truth for what's done, what's next, and the rationale behind the order.

## Why we're building this

Hymba's hybrid head design — running attention and Mamba SSM in **parallel within the same layer**, sharing a single residual stream — is unusual and arguably under-explored. Most current "hybrid" LLMs (Jamba, Falcon-Mamba, Zamba) interleave attention and SSM blocks across the depth dimension; Hymba mixes them across the width dimension instead. The architecture also adds learnable meta tokens and cross-layer KV sharing, which together push down both memory and FLOPs for a given quality target.

Whether or not Hymba itself reaches wide adoption, this design has real research value, and an MLX implementation lowers the experimentation cost on Apple Silicon hardware. That is the motivation for this port.

## Phase 0 — HuggingFace baseline

**Goal:** prove the model runs at all on this Mac and capture reference outputs.

**Deliverable:** `scripts/00_baseline_hf.py` produces, for a fixed set of prompts:
- token-level logits of the first 8 generated steps
- a full greedy generation of 64 tokens
- prefill and decode tokens/second
- the final hidden state of each layer for a single short prompt

All artifacts are written to `tests/fixtures/ground_truth/` and form the contract against which the MLX port is verified.

**Done when:** the script runs end-to-end, fixtures are committed (small ones) or reproducible (large ones), and we have a number for "HF tokens/sec on M2 16 GB" to compare against later.

## Phase 1 — Architecture study

**Goal:** internalize the reference implementation before writing a single MLX line.

**Deliverable:** `docs/architecture.md` with:
- a forward-pass diagram of `HymbaForCausalLM`
- the exact shape and dtype of every tensor crossing a layer boundary
- a table mapping each parameter name in the HF checkpoint to its MLX counterpart
- a list of every primitive that is already in `mlx-lm` (mamba, RoPE, sliding-window) and can be reused vs. those we have to write (parallel hybrid head, meta tokens, cross-layer KV cache)
- explicit notes on quirks: cross-layer KV-sharing pattern, sliding-window layer indices, meta-token initialization

**Done when:** a reviewer who has never read the Hymba paper can follow the document and predict the shape of any intermediate tensor.

## Phase 2 — Per-component implementation in MLX

**Goal:** stand up each MLX module in isolation and unit-test it.

**Deliverables:**
- `layers/meta_tokens.py` — straightforward `nn.Embedding` for the learnable prefix
- `layers/mamba_block.py` — wrapper over `mlx_lm.models.mamba2` primitives, adapting dims to fit a parallel head
- `layers/hybrid_head.py` — runs attention and Mamba in parallel within the same layer and merges the outputs (this is the novel block)
- `layers/cross_layer_cache.py` — structural type for the shared-KV cache
- `model.py` — `HymbaModel` assembled from the above plus an embedding and an LM head

Each module ships with a unit test that feeds a fixed random input through it and compares against the same input fed through the corresponding reference snippet (no gradients, no training, just forward parity).

**Done when:** `pytest tests/test_components.py` is green.

## Phase 3 — Weight converter

**Goal:** turn the HF safetensors into an MLX-format directory loadable by our `load()`.

**Deliverable:** `src/mlx_hymba/convert.py` and `scripts/02_convert_weights.py`. The converter:
- downloads (or accepts a local path to) the HF repo
- iterates over safetensor files
- remaps parameter names according to the table in `docs/architecture.md`
- handles required reshapes / permutations
- optionally quantizes (4-bit / 8-bit)
- writes `weights.safetensors` (MLX-flavored), `config.json`, and the original tokenizer files into the output directory

**Done when:** running the converter and then `mlx_hymba.load(...)` returns a model whose parameter set has the same shape map as the HF reference.

## Phase 4 — Numerical parity

**Goal:** prove the MLX model computes the same thing as the HF reference.

**Approach:** layer-by-layer diff. For one fixed short prompt, feed both models the same tokens and compare:
- embedding output
- output of each decoder layer
- final hidden state
- logits

Tolerance: `max(abs(diff)) < 1e-3` for `float16` and `< 1e-4` for `float32`. When a layer diverges, bisect inside it until the offending op is identified.

**Deliverable:** `tests/test_parity.py` reports per-layer max-diff in a table, and the converted model also matches HF's first 8 greedy tokens for the canonical prompt.

## Phase 5 — Incremental generation

**Goal:** generation with KV cache (attention) + SSM state (Mamba) working end-to-end.

**Deliverables:**
- `mlx_hymba.generate` produces text in token-by-token streaming mode
- The KV / SSM caches survive multiple `generate()` calls when reused
- The opt-in `mlx_hymba.integrations.mlx_lm` registration is enabled so `mlx_lm.generate`, `mlx_lm.server`, and downstream tools (Continue, etc.) pick Hymba up
- Performance number: tokens/sec for `Hymba-1.5B-Instruct` Q4 on M2 16 GB

**Done when:** the model serves a 256-token reply from the prompt cache in `mlx_lm.server` and beats the HF baseline tokens/sec by at least 3×.

## Phase 6 — Quantization

**Goal:** 4-bit / 8-bit quantization with minimal quality loss.

The SSM is known to be sensitive to low precision, so this phase explicitly evaluates how much quality drops and whether the Mamba block needs to be kept at higher precision while the attention path quantizes normally.

**Deliverable:** a quality table (perplexity on a small held-out set) for fp16 / Q8 / Q4 (full) / Q4 (attention only, SSM at fp16).

## Phase 7 — Polish, docs, public release

**Goal:** ship a v0.1 of the package that is genuinely good — well-structured, well-documented, well-tested — rather than rushed.

Concrete deliverables:
- Every public module has a docstring matching the conventions used in `mlx-lm`.
- The README has a Quick Start that works in five minutes for someone landing cold on the repo.
- `docs/architecture.md` is finalized and kept in sync with the code.
- `docs/converting.md` documents the HF → MLX weight conversion end-to-end.
- A short `examples/` directory with at least one self-contained generation script.
- PyPI publish under the name `mlx-hymba`.

## Note on a potential upstream PR

A PR to `ml-explore/mlx-lm` ("native" Hymba support inside that repo) is **explicitly not a goal of v0.1**. The reasons:

- The upstream maintainers reasonably prefer high-traction architectures in mainline; Hymba is niche today (~500 HF downloads).
- The standalone package gives this project an identity, a roadmap, and a release cadence we control.
- The code translates trivially from this package's layout to mlx-lm's `mlx_lm/models/hymba.py` shape if we ever want to donate it later, so nothing is lost by waiting.

Revisit only if the package gains real usage (issues, downloads, stars) and there is community demand.

---

## Tracking

Use the GitHub project board (TBD) for the in-flight tasks of the current phase. Phase transitions are gated on the "Done when" criterion above being met.
