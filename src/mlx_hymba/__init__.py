"""mlx-hymba: Apple Silicon (MLX) port of NVIDIA's Hymba hybrid LLM architecture.

Public API
----------

>>> from mlx_hymba import load, generate
>>> model, tokenizer = load("path/to/Hymba-1.5B-Instruct-mlx")
>>> print(generate(model, tokenizer, prompt="Hello,", max_tokens=64))

The package can also be opted in to mlx-lm's dispatcher:

>>> import mlx_hymba.integrations.mlx_lm  # one-time registration
>>> from mlx_lm import load
>>> model, tokenizer = load("path/to/Hymba-1.5B-Instruct-mlx")
"""

from __future__ import annotations

__version__ = "0.1.0.dev0"

# Public API surface. Implementations land as phases progress; importing the
# package itself should stay cheap and not pull MLX or transformers.
__all__ = [
    "__version__",
    "HymbaModel",       # top-level: from_pretrained + generate + __call__
    "HymbaConfig",      # configuration dataclass
    "load",             # functional API: load(repo_or_path) -> (model, tokenizer)
    "generate",         # functional API: generate(model, tokenizer, prompt, ...)
    "convert",          # functional API: convert HF -> MLX
    # Aliases kept for back-compat with earlier dev snapshots.
    "Config",
    "Model",
    "HymbaForCausalLM",
    "HymbaBackbone",
]


def __getattr__(name: str):
    # Lazy imports so `import mlx_hymba` stays cheap and doesn't fail if a
    # consumer only wants e.g. the version string at install time.
    if name in ("HymbaModel", "Model", "HymbaForCausalLM"):
        from .model import HymbaModel
        return HymbaModel
    if name == "HymbaBackbone":
        from .model import HymbaBackbone
        return HymbaBackbone
    if name in ("HymbaConfig", "Config"):
        from .config import HymbaConfig
        return HymbaConfig
    if name == "load":
        from .loader import load
        return load
    if name == "generate":
        from .generation import generate
        return generate
    if name == "convert":
        from .convert import convert
        return convert
    raise AttributeError(f"module 'mlx_hymba' has no attribute {name!r}")
