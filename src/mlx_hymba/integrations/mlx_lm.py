"""Opt-in registration of Hymba into mlx-lm's dispatcher.

Importing this module wires the ``hymba`` ``model_type`` (as found in HF
``config.json``) into ``mlx_lm.utils._get_classes`` so that

    from mlx_lm import load
    load("path/to/Hymba-1.5B-Instruct-mlx")

resolves to our HymbaModel. Useful when driving the model through anything
that already speaks mlx-lm — its CLI, its OpenAI-compatible server, IDE
extensions, etc.

Lands in Phase 5 (once the standalone model is generation-ready). The shape
of mlx-lm's internal dispatch can change between versions; this module is
the only place that should depend on it.
"""

from __future__ import annotations


def register() -> None:
    """Register Hymba into mlx-lm. Called once on import.

    Implementation lands in Phase 5. The plan is to either:
      a) monkey-patch mlx_lm.utils._get_classes to recognize 'hymba', or
      b) inject our module into sys.modules under the path mlx-lm imports.
    Decision depends on which approach survives mlx-lm updates more cleanly;
    we'll pin it in docs/architecture.md when implemented.
    """
    raise NotImplementedError(
        "Integration with mlx-lm lands in Phase 5. See docs/roadmap.md."
    )


# Auto-register on import so users only need `import mlx_hymba.integrations.mlx_lm`.
# Commented out while register() is a stub to avoid blowing up on import.
# register()
