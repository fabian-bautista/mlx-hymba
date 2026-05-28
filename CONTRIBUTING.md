# Contributing

Thanks for your interest. This is a small project at an early stage; the goal of this document is to make collaboration painless without imposing process for its own sake.

## Before you start work

1. Check `docs/roadmap.md` for the current phase. Most contributions during phases 0–5 should land within the current phase rather than skipping ahead.
2. Open an issue (or comment on an existing one) describing what you plan to do. This avoids two people implementing the same module differently.
3. If you found a real bug — independent of the roadmap — feel free to open a PR directly.

## Development setup

```bash
git clone https://github.com/fabbagar83/mlx-hymba.git
cd mlx-hymba
make install-hf   # creates .venv with PyTorch + transformers + dev tools
```

## Definition of "ready to merge"

- `pytest` is green
- For numerical code: at least one parity test against the HF reference, with the tolerance and the prompt used recorded in the test
- New public symbols are documented in their module docstring and exported from `src/mlx_hymba/__init__.py`
- README and `docs/roadmap.md` reflect the change if user-visible

## Code style

- `ruff format` and `ruff check` (configured in `pyproject.toml`)
- Type hints on public functions
- Comments only when they explain *why*, not *what*

## Reporting bugs

A useful bug report includes: OS + chip, Python version, `mlx` and `mlx-lm` versions, the smallest reproducer you can produce, and the actual vs. expected behavior.
