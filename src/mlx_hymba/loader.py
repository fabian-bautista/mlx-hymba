"""Load a Hymba model — either from a local MLX directory or directly from
a HuggingFace repo id (transparent conversion + cache).

Two-line usage:

    from mlx_hymba import load
    model, tokenizer = load("nvidia/Hymba-1.5B-Instruct")   # auto-converts + caches
    # or:
    model, tokenizer = load("./Hymba-1.5B-Instruct-mlx-q4")  # local dir

When given a HuggingFace repo id, the loader:
  1. Looks for a previously-converted copy under ``~/.cache/mlx-hymba/<slug>``.
  2. If not found, downloads the HF weights and runs ``mlx_hymba.convert``
     into that cache dir (Q4 quantization by default — change with the
     ``quantize`` arg).
  3. Loads from the cache as if it were any other local MLX model.

So the second time you call ``load("nvidia/Hymba-1.5B-Instruct")`` it
just reads the cache; no re-download, no re-conversion.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from .config import HymbaConfig
from .model import HymbaForCausalLM


DEFAULT_CACHE_ROOT = Path(
    os.environ.get(
        "MLX_HYMBA_CACHE",
        str(Path.home() / ".cache" / "mlx-hymba"),
    )
)


def load(
    path_or_repo: str | Path,
    *,
    quantize: str = "q4",
    q_group_size: int = 64,
    dtype: str = "bfloat16",
    cache_dir: str | Path = DEFAULT_CACHE_ROOT,
    force_convert: bool = False,
) -> Tuple[HymbaForCausalLM, object]:
    """Load a Hymba model from a local MLX dir or a HuggingFace repo id.

    Parameters
    ----------
    path_or_repo : str | Path
        Either a path to an already-converted MLX directory (as produced
        by ``mlx_hymba.convert``), or a HuggingFace repo id like
        ``"nvidia/Hymba-1.5B-Instruct"``. The two cases are distinguished
        by whether the path exists on the local filesystem.
    quantize : {"q4", "q8", "fp16", "bf16"}
        Quantization to apply when auto-converting from HF. Ignored when
        ``path_or_repo`` is an already-converted local directory.
        Default ``"q4"`` (4-bit, ~3× smaller than bf16).
    q_group_size : int
        Quantization group size; passed through to ``mlx.nn.quantize``.
    dtype : str
        ``"bfloat16"`` (default), ``"float16"`` or ``"float32"``. The
        dtype of *non-quantized* weights. Mamba's dt_proj stays at this
        precision (it's small and not divisible by typical group sizes).
    cache_dir : str | Path
        Where auto-converted models are stored. Override with the
        environment variable ``MLX_HYMBA_CACHE``.
    force_convert : bool
        If True, re-convert even when a cached version exists.

    Returns
    -------
    (model, tokenizer)
        ``model`` is a ``HymbaForCausalLM`` ready for inference (weights
        loaded, eval mode). ``tokenizer`` is a HuggingFace fast tokenizer.

    Examples
    --------
    >>> # First call: downloads + converts (a few minutes the first time).
    >>> model, tok = load("nvidia/Hymba-1.5B-Instruct")
    >>> # Subsequent calls: instant (reads from cache).
    >>> model, tok = load("nvidia/Hymba-1.5B-Instruct")
    >>> # Or point at an already-converted local dir:
    >>> model, tok = load("./Hymba-1.5B-Instruct-mlx-q4")
    """
    src_path = Path(path_or_repo)
    if src_path.is_dir():
        return _load_local(src_path)

    # Treat as a HuggingFace repo id and resolve via the cache.
    cache_path = _ensure_converted(
        repo_id=str(path_or_repo),
        cache_dir=Path(cache_dir),
        quantize=quantize,
        q_group_size=q_group_size,
        dtype=dtype,
        force_convert=force_convert,
    )
    return _load_local(cache_path)


def _ensure_converted(
    *,
    repo_id: str,
    cache_dir: Path,
    quantize: str,
    q_group_size: int,
    dtype: str,
    force_convert: bool,
) -> Path:
    """Return a path to a converted MLX dir for ``repo_id``, converting if needed."""
    slug = f"{repo_id.replace('/', '_')}__{quantize}__gs{q_group_size}__{dtype}"
    out_dir = cache_dir / slug

    if not force_convert and (out_dir / "weights.safetensors").exists():
        return out_dir

    # Lazy import so a user that only loads local dirs doesn't need huggingface_hub.
    from .convert import convert

    print(f"[mlx-hymba] converting {repo_id} -> {out_dir}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    convert(
        hf_model=repo_id,
        mlx_path=out_dir,
        quantize=quantize in ("q4", "q8"),
        q_bits={"q4": 4, "q8": 8}.get(quantize, 4),
        q_group_size=q_group_size,
        dtype="bfloat16" if quantize in ("q4", "q8") else dtype,
    )
    return out_dir


def _load_local(path: Path) -> Tuple[HymbaForCausalLM, object]:
    """Load a model from a directory produced by ``mlx_hymba.convert``."""
    if not path.is_dir():
        raise FileNotFoundError(f"not a directory: {path}")

    config_path = path / "config.json"
    weights_path = path / "weights.safetensors"
    if not config_path.exists():
        raise FileNotFoundError(f"config.json missing in {path}")
    if not weights_path.exists():
        raise FileNotFoundError(f"weights.safetensors missing in {path}")

    cfg_dict = json.loads(config_path.read_text())
    cfg = HymbaConfig.from_dict(cfg_dict)
    quant_info = cfg_dict.get("quantization")

    model = HymbaForCausalLM(cfg)

    if quant_info is not None:
        gs = quant_info["group_size"]
        def _can_quantize(p, module):
            return isinstance(module, nn.Linear) and module.weight.shape[-1] % gs == 0
        nn.quantize(
            model,
            group_size=gs,
            bits=quant_info["bits"],
            class_predicate=_can_quantize,
        )

    weights = mx.load(str(weights_path))
    model.load_weights(list(weights.items()))
    model.eval()

    tokenizer = _load_tokenizer(path)
    return model, tokenizer


def _load_tokenizer(path: Path):
    try:
        from transformers import AutoTokenizer
    except ImportError as e:
        raise RuntimeError(
            "transformers is required to load the tokenizer. "
            "Install with `pip install transformers`."
        ) from e
    return AutoTokenizer.from_pretrained(str(path), trust_remote_code=False)
