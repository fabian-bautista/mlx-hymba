# Publishing `mlx-hymba` to PyPI

End-to-end guide to make `pip install mlx-hymba` work for the world. ~30 minutes the first time, ~5 minutes for every release after that.

## One-time setup

1. **Create a PyPI account**: https://pypi.org/account/register/
   Also create a TestPyPI account at https://test.pypi.org/account/register/ (separate creds; useful to dry-run a release).

2. **Install the publishing tools**:
   ```bash
   pip install --upgrade build twine
   ```

3. **Create an API token** at https://pypi.org/manage/account/token/
   - Name: `mlx-hymba` (or anything)
   - Scope: "Entire account" the first time (later you can scope to the specific project)
   - Copy the token — it's shown only once.

4. **Store the token** in `~/.pypirc`:
   ```ini
   [pypi]
   username = __token__
   password = pypi-<your token here>

   [testpypi]
   repository = https://test.pypi.org/legacy/
   username = __token__
   password = pypi-<your test token here>
   ```
   Set permissions: `chmod 600 ~/.pypirc`.

## Release checklist (every version)

1. Bump the version in `pyproject.toml`:
   ```
   version = "0.1.0"     # was "0.1.0.dev0"
   ```
   Follow semver: `0.1.0` → `0.1.1` for patches, `0.2.0` for new features, `1.0.0` for stable.

2. Make sure `git status` is clean and tests pass:
   ```bash
   git status   # nothing uncommitted
   pytest -q    # all green
   ```

3. **Build** wheel + sdist:
   ```bash
   rm -rf dist/ build/ src/*.egg-info/
   python -m build
   # Produces dist/mlx_hymba-0.1.0-py3-none-any.whl
   # and     dist/mlx_hymba-0.1.0.tar.gz
   ```

4. **Inspect** the built archives:
   ```bash
   ls -lh dist/
   tar -tzf dist/mlx_hymba-*.tar.gz | head -30   # confirm src/, README, LICENSE included
   unzip -l dist/mlx_hymba-*.whl | head -30
   ```

5. **Dry-run on TestPyPI first** (recommended):
   ```bash
   twine upload --repository testpypi dist/*
   # Then in a fresh venv:
   pip install --index-url https://test.pypi.org/simple/ \
               --extra-index-url https://pypi.org/simple \
               mlx-hymba
   python -c "from mlx_hymba import HymbaModel; print('ok')"
   ```

6. **Real publish**:
   ```bash
   twine upload dist/*
   ```
   In <30s the package is live at https://pypi.org/project/mlx-hymba/

7. **Tag the release** in git:
   ```bash
   git tag v0.1.0 -m "Release v0.1.0"
   git push origin v0.1.0
   ```

8. **Verify** from a clean environment:
   ```bash
   python -m venv /tmp/check && source /tmp/check/bin/activate
   pip install mlx-hymba
   python -c "from mlx_hymba import HymbaModel; print('ok')"
   ```

## When in doubt

- **Yanked a release by mistake?** PyPI lets you "yank" but not delete a version. Bump to the next patch and re-upload.
- **`twine` says the version already exists?** PyPI is immutable; bump the version in `pyproject.toml`, rebuild, re-upload.
- **Tarball is huge (>1 MB)?** Check `MANIFEST.in` and the `find-packages` config in `pyproject.toml`. Common culprits: vendored model weights, `hf_cache/`, `.venv/`, `dist/` itself. Use `--exclude` or fix the `.gitignore`-style rules.
- **First release feels scary?** Use TestPyPI exclusively for the first few rounds. Test installs and imports work before going to real PyPI — once a version is on PyPI proper, it's there forever.

## Why this is worth doing

Without PyPI, every user has to clone the repo and `pip install -e .`. With PyPI, the documented quick start works:

```python
# What anyone on the planet can run in one line:
pip install mlx-hymba
```

Followed by the canonical three-line use shown in `README.md`. That is what separates "a script I shared on GitHub" from "a library people adopt".
