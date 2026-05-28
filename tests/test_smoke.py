"""Smoke tests: the package imports, exposes the documented API surface,
and lazy-imports work."""

from __future__ import annotations


def test_package_imports():
    import mlx_hymba
    assert hasattr(mlx_hymba, "__version__")


def test_public_api_attributes():
    import mlx_hymba
    for name in ("Config", "Model", "load", "generate", "convert"):
        # __getattr__ triggers the lazy import; just checking it resolves.
        assert getattr(mlx_hymba, name) is not None, f"missing public attr: {name}"


def test_config_from_dict():
    from mlx_hymba import Config
    cfg = Config.from_dict({"vocab_size": 12345, "hidden_size": 256, "unknown_key": "ignored"})
    assert cfg.vocab_size == 12345
    assert cfg.hidden_size == 256
