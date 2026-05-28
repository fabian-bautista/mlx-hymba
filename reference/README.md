# reference/

Vendored, **read-only** copies of NVIDIA's Hymba implementation files, pulled from `nvidia/Hymba-1.5B-Instruct` on HuggingFace.

- `modeling_hymba.py` — the full PyTorch model (~2,650 lines)
- `configuration_hymba.py` — config dataclass
- `config.json` — actual hyperparameters of `Hymba-1.5B-Instruct`

These files exist so the port can be developed and reviewed side-by-side with the reference. **Do not modify them.** If they need to be updated, re-run the download in `scripts/00_baseline_hf.py` (or its `huggingface_hub` snippet) so the source of truth stays the upstream repo.

Hymba paper: https://arxiv.org/abs/2411.13676
HF repo:     https://huggingface.co/nvidia/Hymba-1.5B-Instruct
