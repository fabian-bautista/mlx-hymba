"""Load a converted Hymba model from a local directory.

Mirrors the ergonomics of `mlx_lm.load`:

    from mlx_hymba import load
    model, tokenizer = load("./Hymba-1.5B-Instruct-mlx")

The directory must contain (as produced by `mlx_hymba.convert`):
  - weights.safetensors
  - config.json
  - tokenizer files (tokenizer.json, tokenizer.model, ...)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import mlx.core as mx
import mlx.nn as nn

from .config import HymbaConfig
from .model import HymbaForCausalLM


def load(path: str | Path) -> Tuple[HymbaForCausalLM, object]:
    """Load a Hymba model + tokenizer from an MLX-format directory.

    Parameters
    ----------
    path : str | Path
        Directory containing weights.safetensors, config.json, and the
        tokenizer files. Typically the output of `mlx_hymba.convert`.

    Returns
    -------
    (model, tokenizer)
        ``model`` is a `HymbaForCausalLM` ready for inference (weights
        loaded, eval mode). ``tokenizer`` is a HuggingFace fast tokenizer.
    """
    path = Path(path)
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

    # Build the model on the meta device (no allocation until weights load).
    model = HymbaForCausalLM(cfg)

    # If the saved weights are quantized, mirror the quantization in the
    # freshly-built model so the parameter shapes match. Apply the same
    # divisibility filter the converter used (Mamba's dt_proj is skipped
    # because dt_rank=100 is not divisible by group_size=64).
    if quant_info is not None:
        gs = quant_info["group_size"]
        def _can_quantize(path, module):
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
    """Build a HuggingFace fast tokenizer from the files in ``path``."""
    try:
        from transformers import AutoTokenizer
    except ImportError as e:
        raise RuntimeError(
            "transformers is required to load the tokenizer. "
            "Install with `pip install transformers`."
        ) from e
    return AutoTokenizer.from_pretrained(str(path), trust_remote_code=False)
