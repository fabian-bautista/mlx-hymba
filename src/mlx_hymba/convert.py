"""Convert nvidia/Hymba-* HuggingFace checkpoints to MLX format.

What this does:
  1. Pulls the HF checkpoint (or reads it from a local dir).
  2. Loads the safetensors directly into MLX arrays via `mx.load`
     (preserves bfloat16 — no detour through numpy).
  3. Remaps every parameter name from the HF layout to the
     `mlx-hymba` layout per docs/architecture.md.
  4. Applies the one tensor reshape needed (depthwise Conv1d weight:
     HF stores `(out, in/groups, kernel)`, MLX wants `(out, kernel, in/groups)`).
  5. Optionally quantizes (4-bit / 8-bit) using `mlx.nn.quantize`.
  6. Writes everything into a self-contained MLX model directory:
       weights.safetensors
       config.json
       tokenizer.* (copied from the source)

The result is consumable by `mlx_hymba.load(...)` (Phase 3.2) and,
once Phase 5 lands the cache, by the rest of the mlx-lm ecosystem.

CLI:

    python -m mlx_hymba.convert \\
        --hf-model nvidia/Hymba-1.5B-Instruct \\
        --mlx-path ./Hymba-1.5B-Instruct-mlx \\
        [--quantize --q-bits 4 --q-group-size 64]
        [--dtype bfloat16|float16|float32]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from .config import HymbaConfig


# ---------------------------------------------------------------------------
# Name remapping
# ---------------------------------------------------------------------------


def _remap_layer_key(hf_key: str) -> Optional[str]:
    """Translate a single HF parameter name into the mlx-hymba equivalent.

    Returns ``None`` for parameters we intentionally skip (e.g. the MoE
    router with a single expert, which is a no-op projection we don't
    instantiate in the MLX model).
    """
    # ---- Top-level non-layer parameters ----
    static = {
        "model.embed_tokens.weight":      "model.embed_tokens.weight",
        "model.final_layernorm.weight":   "model.final_layernorm.weight",
        # HF stores memory_tokens as a bare nn.Parameter; in MLX we wrap
        # it in a `MemoryTokens` module whose only field is `.weight`.
        "model.memory_tokens":            "model.memory_tokens.weight",
    }
    if hf_key in static:
        return static[hf_key]

    # ---- Per-layer parameters ----
    # Pattern: model.layers.{i}.{tail}
    if not hf_key.startswith("model.layers."):
        return None  # unknown top-level key — skip rather than misroute

    # Split off the layer index.
    rest = hf_key[len("model.layers."):]
    layer_idx_str, _, tail = rest.partition(".")
    base = f"model.layers.{layer_idx_str}"

    # The mamba.* names that translate one-to-one inside the block.
    mamba_passthrough = {
        "mamba.in_proj.weight":         f"{base}.block.in_proj.weight",
        "mamba.in_proj.bias":           f"{base}.block.in_proj.bias",
        "mamba.out_proj.weight":        f"{base}.block.out_proj.weight",
        "mamba.out_proj.bias":          f"{base}.block.out_proj.bias",
        "mamba.conv1d.weight":          f"{base}.block.mamba.conv1d.weight",
        "mamba.conv1d.bias":            f"{base}.block.mamba.conv1d.bias",
        # ModuleList[0] in HF: collapsed to a single attribute in MLX.
        "mamba.x_proj.0.weight":        f"{base}.block.mamba.x_proj.weight",
        "mamba.dt_proj.0.weight":       f"{base}.block.mamba.dt_proj.weight",
        "mamba.dt_proj.0.bias":         f"{base}.block.mamba.dt_proj.bias",
        # ParameterList[0] in HF: bare parameter in MLX.
        "mamba.A_log.0":                f"{base}.block.mamba.A_log",
        "mamba.D.0":                    f"{base}.block.mamba.D",
        # Inner Mamba layernorms.
        "mamba.dt_layernorm.weight":    f"{base}.block.mamba.dt_norm.weight",
        "mamba.B_layernorm.weight":     f"{base}.block.mamba.B_norm.weight",
        "mamba.C_layernorm.weight":     f"{base}.block.mamba.C_norm.weight",
        # Pre-average norms in HymbaBlock (renamed for clarity in MLX).
        "mamba.pre_avg_layernorm1.weight": f"{base}.block.attn_norm.weight",
        "mamba.pre_avg_layernorm2.weight": f"{base}.block.mamba_norm.weight",
        # Layer-level pre/post norms.
        "input_layernorm.weight":       f"{base}.input_layernorm.weight",
        "pre_moe_layernorm.weight":     f"{base}.pre_mlp_layernorm.weight",
        # MoE collapses to a single MLP when num_experts == 1.
        "moe.experts.0.gate_proj.weight": f"{base}.mlp.gate_proj.weight",
        "moe.experts.0.up_proj.weight":   f"{base}.mlp.up_proj.weight",
        "moe.experts.0.down_proj.weight": f"{base}.mlp.down_proj.weight",
    }
    if tail in mamba_passthrough:
        return mamba_passthrough[tail]

    # The single-expert router has no meaningful weights in our model;
    # skip rather than store it.
    if tail == "moe.router.weight":
        return None

    return None  # unknown tail


def _reshape_for_mlx(mlx_key: str, tensor: mx.array) -> mx.array:
    """Apply the few tensor reshapes the MLX module shapes demand.

    Currently only the depthwise Conv1d weight needs a swap:
      HF  : (out_channels, in_channels / groups, kernel_size)
      MLX : (out_channels, kernel_size, in_channels / groups)
    """
    if mlx_key.endswith(".mamba.conv1d.weight"):
        # Swap the kernel and channel-per-group axes.
        return tensor.transpose(0, 2, 1)
    return tensor


def _to_dtype(t: mx.array, dtype: Optional[mx.Dtype]) -> mx.array:
    if dtype is None or t.dtype == dtype:
        return t
    return t.astype(dtype)


# ---------------------------------------------------------------------------
# Top-level convert function
# ---------------------------------------------------------------------------


def convert(
    hf_model: str,
    mlx_path: str | Path,
    quantize: bool = False,
    q_bits: int = 4,
    q_group_size: int = 64,
    dtype: str = "bfloat16",
) -> Path:
    """Convert a HuggingFace Hymba checkpoint into an MLX-format directory.

    Parameters
    ----------
    hf_model : str
        HuggingFace repo id (e.g. ``"nvidia/Hymba-1.5B-Instruct"``) or
        path to a local directory that already contains a HF checkpoint.
    mlx_path : str | Path
        Output directory. Created if missing.
    quantize : bool
        If True, the resulting model is quantized via mlx.nn.quantize before
        being saved. Recommended for inference. Set False to keep full precision.
    q_bits, q_group_size : int
        Forwarded to mlx.nn.quantize. 4-bit + group_size=64 is typical for
        on-device inference; 8-bit is safer for accuracy-sensitive use.
    dtype : str
        Destination dtype for the non-quantized tensors. ``"bfloat16"`` is the
        model's native precision and recommended. Use ``"float16"`` if you
        need broader compatibility or ``"float32"`` for parity / debugging.

    Returns
    -------
    Path
        The output directory.
    """
    dtype_map = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}
    if dtype not in dtype_map:
        raise ValueError(f"dtype must be one of {list(dtype_map)}, got {dtype!r}")
    target_dtype = dtype_map[dtype]

    src = _resolve_source(hf_model)
    dst = Path(mlx_path)
    dst.mkdir(parents=True, exist_ok=True)

    # ---- 1. Load HF safetensors (single file for Hymba-1.5B) ----
    safetensor_files = sorted(src.glob("model*.safetensors"))
    if not safetensor_files:
        raise FileNotFoundError(f"No safetensors in {src}")
    print(f"[convert] loading {len(safetensor_files)} safetensors file(s) from {src}")
    weights: dict[str, mx.array] = {}
    for f in safetensor_files:
        weights.update(mx.load(str(f)))

    # ---- 2. Remap names + reshape ----
    out_weights: dict[str, mx.array] = {}
    skipped: list[str] = []
    unmapped: list[str] = []
    for hf_key, tensor in weights.items():
        mlx_key = _remap_layer_key(hf_key)
        if mlx_key is None:
            skipped.append(hf_key)
            continue
        if mlx_key in out_weights:
            unmapped.append(f"DUPLICATE MLX KEY: {hf_key} -> {mlx_key}")
            continue
        tensor = _reshape_for_mlx(mlx_key, tensor)
        tensor = _to_dtype(tensor, target_dtype)
        out_weights[mlx_key] = tensor

    print(f"[convert] mapped {len(out_weights)} tensors; "
          f"skipped {len(skipped)} (single-expert router etc.)")
    if unmapped:
        for msg in unmapped[:10]:
            print(f"  WARN: {msg}")

    # ---- 3. Optional quantization ----
    if quantize:
        print(f"[convert] quantizing to {q_bits}-bit (group_size={q_group_size}) ...")
        out_weights = _quantize_weights(
            out_weights, src, q_bits=q_bits, q_group_size=q_group_size,
        )

    # ---- 4. Write weights + config + tokenizer ----
    out_safetensors = dst / "weights.safetensors"
    mx.save_safetensors(str(out_safetensors), out_weights)
    print(f"[convert] saved {len(out_weights)} tensors -> {out_safetensors.name}")

    # Copy + augment the HF config.json (we add a flag the loader can use).
    hf_cfg = json.loads((src / "config.json").read_text())
    if quantize:
        hf_cfg["quantization"] = {"group_size": q_group_size, "bits": q_bits}
    (dst / "config.json").write_text(json.dumps(hf_cfg, indent=2))

    # Copy tokenizer files (every file the HF dir has, minus the heavy ones).
    for f in src.iterdir():
        if not f.is_file():
            continue
        if f.suffix in {".safetensors", ".bin"}:
            continue
        if f.name in {"config.json", ".gitattributes"}:
            continue
        if f.suffix == ".py":
            continue  # we don't need the trust_remote_code modeling
        shutil.copy2(f, dst / f.name)

    print(f"[convert] done -> {dst.resolve()}")
    return dst


def _resolve_source(hf_model: str) -> Path:
    """Return a local directory containing the HF checkpoint.

    Accepts either a path to an existing local dir or a HuggingFace repo id.
    For the latter, the repo is snapshot-downloaded to the HF cache.
    """
    p = Path(hf_model)
    if p.is_dir():
        return p
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise RuntimeError(
            "huggingface_hub is required to download HF repos. "
            "Install with `pip install huggingface_hub`."
        ) from e
    print(f"[convert] downloading {hf_model} ...")
    return Path(snapshot_download(repo_id=hf_model))


def _quantize_weights(
    weights: dict[str, mx.array],
    hf_source: Path,
    *,
    q_bits: int,
    q_group_size: int,
) -> dict[str, mx.array]:
    """Quantize an mlx-hymba weight dict via mlx.nn.quantize.

    Only ``nn.Linear`` layers whose weight last-dimension is divisible by
    ``q_group_size`` are quantized. The Mamba ``dt_proj`` weight
    (shape ``(intermediate_size, dt_rank=100)``) is intentionally
    skipped because 100 isn't divisible by 64 — it's a small layer
    where the memory savings would be negligible anyway.
    """
    from .model import HymbaForCausalLM

    cfg = HymbaConfig.from_dict(json.loads((hf_source / "config.json").read_text()))
    model = HymbaForCausalLM(cfg)
    model.load_weights(list(weights.items()))

    def _can_quantize(path: str, module) -> bool:
        # `nn.quantize` calls this with (path_str, submodule). Returning True
        # quantizes; False keeps it at full precision.
        if not isinstance(module, nn.Linear):
            return False
        if module.weight.shape[-1] % q_group_size != 0:
            return False
        return True

    nn.quantize(model, group_size=q_group_size, bits=q_bits, class_predicate=_can_quantize)

    from mlx.utils import tree_flatten
    return dict(tree_flatten(model.parameters()))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python -m mlx_hymba.convert", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hf-model", required=True,
                   help='HuggingFace repo id (e.g. "nvidia/Hymba-1.5B-Instruct") or local dir.')
    p.add_argument("--mlx-path", required=True, help="Output directory for the MLX model.")
    p.add_argument("--quantize", action="store_true",
                   help="Quantize weights via mlx.nn.quantize.")
    p.add_argument("--q-bits", type=int, default=4, choices=[2, 3, 4, 6, 8])
    p.add_argument("--q-group-size", type=int, default=64)
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    args = p.parse_args(argv)

    convert(
        hf_model=args.hf_model,
        mlx_path=args.mlx_path,
        quantize=args.quantize,
        q_bits=args.q_bits,
        q_group_size=args.q_group_size,
        dtype=args.dtype,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
