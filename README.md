# mlx-hymba

**Run NVIDIA's [Hymba](https://arxiv.org/abs/2411.13676) hybrid LLM on Apple Silicon (M1 / M2 / M3 / M4) using [MLX](https://github.com/ml-explore/mlx).**

> *Hymba on Mac. Hymba on MLX. Hymba without CUDA.*

`mlx-hymba` is a standalone Python package that ports NVIDIA's Hymba — a hybrid architecture combining **parallel attention + Mamba State-Space Model heads inside the same layer** — from CUDA-only PyTorch to native Apple Silicon via MLX. The upstream reference implementation requires Ampere-class GPUs (A100+) and the `flash_attn` / `mamba_ssm` / `causal_conv1d` CUDA kernels, none of which run on Mac. This package makes the model runnable on a MacBook without any of that.

## Why this exists

Several real reasons people are searching for this:

- **"How do I run Hymba on my Mac / MacBook / M1 / M2 / M3?"** — the official `nvidia/Hymba-*` models require CUDA. This package fills that gap.
- **"Hymba doesn't work on T4 / V100 / Pascal / Turing"** — same root cause: NVIDIA only tested with Ampere+ kernels. The code paths NVIDIA shipped for non-CUDA fallbacks (`sdpa`, `eager`) have bugs around their cross-layer KV sharing and memory tokens. `mlx-hymba` replaces all of that with a clean MLX-native implementation.
- **"There's no `mlx-community/Hymba-*` model on HuggingFace"** — true at the time of writing. This package provides the converter so anyone can produce one.
- **"I want to experiment with hybrid SSM + attention architectures on Apple Silicon"** — Hymba is the most interesting design here (parallel within a layer, not stacked across depth like Jamba). MLX makes it cheap to iterate.

## Status

v0.1 working on Apple Silicon end-to-end. Tested on M2 16 GB.

Measured locally with `nvidia/Hymba-1.5B-Instruct` (1.5 B parameters):

| Variant | Size on disk | Decode speed (M2) | Quality |
|---|---|---|---|
| `bf16` | 3.05 GB | ~5 tok/s | matches HuggingFace top-1 |
| `4-bit` (group_size 64) | **0.95 GB** | **~30 tok/s** | coherent text, no visible drift |

Phase tracker:

- [x] Phase 0 — HuggingFace baseline + ground-truth fixtures
- [x] Phase 1 — Architecture study (see [`docs/architecture.md`](docs/architecture.md))
- [x] Phase 2 — Per-component MLX implementation
- [x] Phase 3 — Weight converter (HF → MLX, with 4-bit / 8-bit quantization)
- [x] Phase 4 — Numerical parity vs HuggingFace reference (parity tests in `tests/test_parity.py`)
- [x] Phase 5 — Incremental generation + KV / Mamba state cache
- [x] Phase 6 — 4-bit quantization
- [x] Phase 7 — Polish, examples, ready for v0.1

## Requirements

- macOS on Apple Silicon (M1 / M2 / M3 / M4)
- Python 3.11 or 3.12
- 8 GB RAM minimum for the 1.5B model in 4-bit, 16 GB recommended

## Installation

Not yet on PyPI. Install from source:

```bash
git clone https://github.com/fabbagar83/mlx-hymba.git
cd mlx-hymba
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .
```

For development (running the HF baseline, parity tests, linting):

```bash
pip install -e ".[hf,dev]"
```

## Quick start (3 lines)

```python
from mlx_hymba import HymbaModel
model = HymbaModel.from_pretrained("nvidia/Hymba-1.5B-Instruct")
print(model.generate("The capital of France is", max_tokens=20))
# > <s> The capital of France is Paris. ...
```

The first call downloads the HuggingFace weights and converts them to MLX 4-bit (~5 minutes, one-time). Subsequent calls read from a transparent cache at `~/.cache/mlx-hymba/`. Override the cache location with the `MLX_HYMBA_CACHE` env var.

### Multi-turn chat (no reprocessing of prior turns)

```python
reply1, cache = model.generate("Hello!", max_tokens=64, return_cache=True)
reply2, cache = model.generate("\nWho are you?", max_tokens=64, cache=cache, return_cache=True)
```

### Generation knobs

```python
model.generate(
    "Write a haiku about the ocean:\n",
    max_tokens=64,
    temperature=0.7,       # 0 = greedy; > 0 enables sampling
    top_p=0.95,            # nucleus sampling (ignored when greedy)
    verbose=True,          # prints prefill/decode tokens/sec
)
```

### Functional API (alternative)

If you prefer not to attach the tokenizer to the model:

```python
from mlx_hymba import load, generate
model, tokenizer = load("nvidia/Hymba-1.5B-Instruct")
print(generate(model, tokenizer, "Hello,", max_tokens=64))
```

### If you prefer to manage the convert step yourself

```bash
python -m mlx_hymba.convert \
  --hf-model nvidia/Hymba-1.5B-Instruct \
  --mlx-path ./Hymba-1.5B-Instruct-mlx-q4 \
  --quantize --q-bits 4 --q-group-size 64
```

Then `HymbaModel.from_pretrained("./Hymba-1.5B-Instruct-mlx-q4")`.

## Converting weights

`mlx_hymba.convert` reads a HuggingFace Hymba checkpoint (either a repo id or a local directory) and writes an MLX-format model directory:

```bash
python -m mlx_hymba.convert \
  --hf-model nvidia/Hymba-1.5B-Instruct \
  --mlx-path ./Hymba-1.5B-Instruct-mlx-q4 \
  --quantize --q-bits 4 --q-group-size 64
```

Flags:
- `--quantize` plus `--q-bits {2,3,4,6,8}` and `--q-group-size N` (default 64). Mamba's `dt_proj` (shape `(intermediate_size, 100)`) is automatically left at full precision because 100 isn't divisible by typical group sizes.
- `--dtype {bfloat16, float16, float32}` for non-quantized tensors. Default `bfloat16` (native).

## Architecture notes

Hymba is a 1.5 B-parameter decoder LM with three things worth knowing:

1. **Hybrid heads in parallel within each layer.** Attention heads and Mamba SSM heads run side-by-side and their outputs are averaged, sharing a single residual stream. This is different from Jamba / Falcon-Mamba (which interleave attention and SSM blocks at different *depths*).
2. **Learnable meta tokens.** 128 trainable tokens are prepended to every sequence as a global memory.
3. **Cross-layer KV sharing.** Adjacent layer pairs share Key/Value projections to cut memory roughly in half.

The novel piece for the port is the parallel hybrid head; Mamba primitives, RoPE, sliding-window attention, and quantization helpers come from `mlx-lm` as a regular dependency. Full design notes live in [`docs/architecture.md`](docs/architecture.md).

## Performance

Numbers to be reported after Phase 5. Target: at least 3× the HuggingFace reference on M2 16 GB for the 1.5 B model at 4-bit quantization.

## Project layout

```
mlx-hymba/
├── src/mlx_hymba/        # the package
│   ├── __init__.py       # public API: load, generate, Model, Config, convert
│   ├── model.py          # top-level Hymba model in MLX
│   ├── config.py         # HymbaConfig dataclass
│   ├── load.py           # standalone weight + tokenizer loader
│   ├── generate.py       # standalone generation helpers
│   ├── convert.py        # HF safetensors -> MLX weight converter
│   ├── layers/
│   │   ├── hybrid_head.py        # parallel attention + Mamba head
│   │   ├── mamba_block.py        # SSM wrapper reusing mlx-lm primitives
│   │   ├── meta_tokens.py        # learnable prefix tokens
│   │   └── cross_layer_cache.py  # shared-KV cache across layers
│   ├── integrations/
│   │   └── mlx_lm.py             # opt-in registration into mlx-lm dispatcher
│   └── _torch_slow_path/         # vendored PyTorch refs of mamba_ssm + causal_conv1d
│                                 # used by the Phase 0 baseline on Mac
├── tests/                # pytest suite (component + parity tests)
├── scripts/              # one-shot scripts (baseline, convert, generate, ...)
├── docs/                 # architecture notes, roadmap, parity reports
├── reference/            # vendored read-only copy of NVIDIA's modeling_hymba.py
└── lab/                  # exploratory notebooks (not packaged)
```

## Frequently asked

**Can I run Hymba on a free Colab (T4 GPU)?**
No, not via the upstream code. T4 is Turing (compute capability 7.5), Flash Attention 2 requires Ampere (8.0+). The `sdpa` and `eager` fallbacks in NVIDIA's code have bugs with Hymba's cross-layer KV sharing and memory tokens. `mlx-hymba` sidesteps both by reimplementing the model in MLX.

**Can I run Hymba on a Mac without this package?**
Not really. The PyTorch slow path that NVIDIA shipped doesn't have a CPU fallback — you'd have to write one. This repo includes that fallback under `src/mlx_hymba/_torch_slow_path/` (vendored from Tri Dao's `mamba_ssm` and `causal_conv1d` reference implementations) and uses it only to capture the ground-truth baseline; the MLX implementation supersedes it once it lands.

**How is this different from `mlx-lm`'s built-in `mamba.py` / `jamba.py`?**
Those are different architectures. Mamba is pure SSM; Jamba interleaves attention and SSM blocks across the model depth. Hymba runs them in parallel **inside** each layer plus adds meta tokens and cross-layer KV sharing — none of which exist in `mlx-lm` today.

**Is this an NVIDIA product?**
No. NVIDIA published the original Hymba weights and PyTorch code (CUDA-only). This is an independent port to MLX so the model can run on Apple Silicon. Hymba paper: [arXiv:2411.13676](https://arxiv.org/abs/2411.13676).

## Contributing

Issues and pull requests welcome. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for setup and the definition of "ready to merge".

## License

Apache License 2.0. See [`LICENSE`](LICENSE).

The NVIDIA reference code vendored under `reference/` is © NVIDIA and distributed under its own license. The `_torch_slow_path/` vendored files are from `state-spaces/mamba` (© Tri Dao, Albert Gu) and `Dao-AILab/causal-conv1d` (© Tri Dao), both under their respective licenses.

---

**Keywords:** Hymba, MLX, Apple Silicon, M1, M2, M3, M4, MacBook, Mac, Mamba, State Space Model, SSM, hybrid LLM, hybrid attention, NVIDIA Hymba, Hymba Mac, Hymba MLX port, Hymba Apple Silicon, on-device LLM, local inference, no CUDA, llama.cpp alternative, mlx-lm plugin, transformers, HuggingFace.
