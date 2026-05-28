#!/usr/bin/env python3
"""Phase 0 — HuggingFace baseline (Apple Silicon edition).

Runs `nvidia/Hymba-1.5B-Instruct` through `transformers` on a Mac and
captures the ground-truth artifacts later phases will validate against.

Workflow
--------
1. Download the model into a local directory (cached after the first run).
2. Replace its `modeling_hymba.py` with our patched copy from
   `reference/modeling_hymba_mps.py` (env-guards the CUDA-only imports —
   flash_attn, mamba_ssm, causal_conv1d — so the model loads on MPS/CPU and
   the built-in PyTorch slow path takes over).
3. Force `attn_implementation="sdpa"` and `use_mamba_kernels=False`.
4. Generate 64 tokens greedily for a fixed prompt set; capture first 8
   logits per prompt and the per-layer hidden states for the first prompt.

All artifacts are written under `tests/fixtures/ground_truth/`.

Usage:
    python scripts/00_baseline_hf.py [--device mps|cpu] [--dtype fp16|bf16|fp32]

Requires the ``hf`` extra: ``pip install -e ".[hf]"``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REFERENCE = REPO_ROOT / "reference"
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "ground_truth"
LOCAL_MODEL_DIR = REPO_ROOT / "hf_cache" / "Hymba-1.5B-Instruct-patched"

CANONICAL_PROMPTS: list[str] = [
    "Hello,",
    "The capital of France is",
    "Write a haiku about the ocean.",
    "def fibonacci(n):",
    "In one sentence, explain what a state-space model is.",
]

HF_REPO = "nvidia/Hymba-1.5B-Instruct"
MAX_NEW_TOKENS = 64
N_LOGIT_STEPS = 8


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", choices=["mps", "cpu"], default="cpu",
                   help="Device for PyTorch. CPU is the safe default — the Hymba slow path is "
                        "stable there; MPS may hit unimplemented op fallbacks.")
    p.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp32",
                   help="Model dtype. fp32 is most accurate (use it for the ground truth that "
                        "the MLX port will be diffed against).")
    p.add_argument("--hf-repo", default=HF_REPO,
                   help=f"HuggingFace model id or local path (default: {HF_REPO}).")
    p.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS,
                   help=f"Tokens to generate per prompt (default: {MAX_NEW_TOKENS}).")
    p.add_argument("--no-hidden-states", action="store_true",
                   help="Skip the per-layer hidden-state capture (saves disk + time).")
    p.add_argument("--skip-generation", action="store_true",
                   help="Skip the timed generation loop; only capture logits + hidden states. "
                        "Useful for a first smoke test before committing to a full baseline run.")
    return p.parse_args()


def stage_patched_model(hf_repo: str) -> Path:
    """Download the model into a local dir and overlay our patched modeling file.

    Returns the local directory ready to feed to `from_pretrained`.
    """
    from huggingface_hub import snapshot_download

    LOCAL_MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)

    print(f"[baseline] downloading {hf_repo} -> {LOCAL_MODEL_DIR} ...")
    t0 = time.perf_counter()
    snapshot_download(
        repo_id=hf_repo,
        local_dir=str(LOCAL_MODEL_DIR),
        local_dir_use_symlinks=False,
    )
    print(f"[baseline] download finished in {time.perf_counter() - t0:.0f}s")

    patched = REFERENCE / "modeling_hymba_mps.py"
    target = LOCAL_MODEL_DIR / "modeling_hymba.py"
    print(f"[baseline] applying patch: {patched.name} -> {target}")
    shutil.copy2(patched, target)

    # Force attn_implementation to "sdpa": Hymba's HymbaModel.__init__
    # overwrites whatever from_pretrained passes with config.attn_implementation_new,
    # so unless we change config.json the model silently builds with flex/flash_attn.
    cfg_path = LOCAL_MODEL_DIR / "config.json"
    cfg = json.loads(cfg_path.read_text())
    if cfg.get("attn_implementation_new") != "sdpa":
        cfg["attn_implementation"] = "sdpa"
        cfg["attn_implementation_new"] = "sdpa"
        cfg_path.write_text(json.dumps(cfg, indent=2))
        print(f"[baseline] patched config.json: attn_implementation* -> sdpa")

    return LOCAL_MODEL_DIR


def main() -> int:
    args = parse_args()

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        print(
            f"ERROR: missing dependency ({e.name}). Install the HF extra:\n"
            f'    pip install -e ".[hf]"',
            file=sys.stderr,
        )
        return 2

    device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        print("WARNING: MPS not available on this machine, falling back to CPU.", file=sys.stderr)
        device = "cpu"

    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]

    FIXTURES.mkdir(parents=True, exist_ok=True)
    local_path = stage_patched_model(args.hf_repo)

    print(f"[baseline] loading from {local_path} on device={device} dtype={args.dtype}...")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(local_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        local_path,
        torch_dtype=dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",  # avoid flex / flash attn paths
    ).to(device)
    model.eval()
    # Belt-and-suspenders: the config field exists in two flavors in Hymba.
    if hasattr(model.config, "use_mamba_kernels"):
        model.config.use_mamba_kernels = False
    print(f"[baseline] loaded in {time.perf_counter() - t0:.1f}s")

    results: dict[str, dict] = {
        "meta": {
            "hf_repo": args.hf_repo,
            "device": device,
            "dtype": args.dtype,
            "max_new_tokens": args.max_new_tokens,
            "n_logit_steps": N_LOGIT_STEPS,
            "transformers_version": __import__("transformers").__version__,
            "torch_version": torch.__version__,
            "patched_modeling": True,
        },
        "per_prompt": {},
    }

    import numpy as np

    for prompt in CANONICAL_PROMPTS:
        print(f"\n[baseline] prompt={prompt!r}")
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        input_len = inputs["input_ids"].shape[1]

        generation = None
        toks_per_sec = 0.0
        gen_secs = 0.0
        new_tokens = 0

        if not args.skip_generation:
            torch.manual_seed(0)
            if device == "mps":
                torch.mps.synchronize()
            gen_start = time.perf_counter()
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    temperature=1.0,
                    top_p=1.0,
                    use_cache=True,
                )
            if device == "mps":
                torch.mps.synchronize()
            gen_secs = time.perf_counter() - gen_start
            new_tokens = out.shape[1] - input_len
            toks_per_sec = new_tokens / gen_secs if gen_secs > 0 else 0.0
            generation = tokenizer.decode(out[0], skip_special_tokens=False)

        # --- per-step logits (slow but deterministic, no sampling) ---
        step_logits = []
        cur = inputs["input_ids"]
        with torch.no_grad():
            for _ in range(N_LOGIT_STEPS):
                fwd = model(cur, use_cache=False)
                next_logits = fwd.logits[:, -1, :].float().cpu().numpy()
                step_logits.append(next_logits)
                next_tok = next_logits.argmax(-1, keepdims=True)
                next_tok_t = torch.as_tensor(next_tok, device=cur.device, dtype=cur.dtype)
                cur = torch.cat([cur, next_tok_t], dim=1)

        # --- optional per-layer hidden states (only for the first prompt) ---
        hidden_states_path = None
        if not args.no_hidden_states and prompt == CANONICAL_PROMPTS[0]:
            with torch.no_grad():
                fwd = model(inputs["input_ids"], output_hidden_states=True, use_cache=False)
            hs = [h.float().cpu().numpy() for h in fwd.hidden_states]
            hidden_states_path = FIXTURES / "hidden_states_prompt0.npz"
            np.savez_compressed(hidden_states_path, *hs)
            print(f"[baseline]   saved {len(hs)} hidden states -> {hidden_states_path.name}")

        slug = "".join(c if c.isalnum() else "_" for c in prompt)[:40]
        logits_path = FIXTURES / f"logits_{slug}.npz"
        np.savez_compressed(logits_path, *step_logits)

        results["per_prompt"][prompt] = {
            "input_length": int(input_len),
            "new_tokens": int(new_tokens),
            "generation": generation,
            "tokens_per_second": float(toks_per_sec),
            "generation_seconds": float(gen_secs),
            "logits_file": logits_path.name,
            "hidden_states_file": hidden_states_path.name if hidden_states_path else None,
        }
        if not args.skip_generation:
            print(f"[baseline]   {new_tokens} tokens in {gen_secs:.2f}s = {toks_per_sec:.2f} tok/s")
            print(f"[baseline]   generation: {generation[:120]!r}{'...' if len(generation) > 120 else ''}")

    summary_path = FIXTURES / "baseline.json"
    summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\n[baseline] summary -> {summary_path}")
    print(f"[baseline] fixtures dir: {FIXTURES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
