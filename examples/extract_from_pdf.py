#!/usr/bin/env python3
"""Extract structured info from a PDF (e.g. a Colombian licitación pliego).

This is a starter template for "feed a long document to mlx-hymba and ask
it to pull out structured fields". The base Hymba-1.5B-Instruct hasn't
been fine-tuned on legal Colombian texts, so quality on technical legal
extraction will be limited — but this script gives you the measurement
loop (tokens, latency, what the model actually returns) so you can
decide what to do next.

Requirements (one-time):
    pip install pypdf

Usage:
    python examples/extract_from_pdf.py path/to/pliego.pdf
    python examples/extract_from_pdf.py path/to/pliego.pdf --question "¿Cuál es el valor estimado del contrato?"
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from mlx_hymba import HymbaModel


DEFAULT_INSTRUCTION = (
    "Lee el documento de licitación a continuación y extrae los siguientes "
    "campos en JSON: nombre_entidad, objeto_del_contrato, valor_estimado, "
    "plazo_de_ejecucion, modalidad_de_seleccion, garantias_exigidas, "
    "experiencia_minima. Si un campo no aparece, ponlo en null.\n\n"
    "Responde solo con el JSON, sin explicaciones."
)


def read_pdf(path: Path) -> str:
    try:
        import pypdf
    except ImportError:
        print(
            "Install pypdf first:\n    pip install pypdf",
            file=sys.stderr,
        )
        sys.exit(2)
    reader = pypdf.PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    text = "\n\n".join(pages).strip()
    return text


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pdf", help="Path to the PDF file to read.")
    p.add_argument("--model", default="nvidia/Hymba-1.5B-Instruct")
    p.add_argument("--max-input-tokens", type=int, default=6000,
                   help="Trim the document text to this many tokens before feeding it "
                        "in. Hymba supports up to 8192; leave a margin for the prompt.")
    p.add_argument("--max-output-tokens", type=int, default=400)
    p.add_argument("--question", default=None,
                   help="Custom question / instruction instead of the default JSON extraction prompt.")
    p.add_argument("--temperature", type=float, default=0.0)
    args = p.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.is_file():
        print(f"file not found: {pdf_path}", file=sys.stderr)
        return 2

    print(f"reading {pdf_path} ...")
    raw_text = read_pdf(pdf_path)
    print(f"  raw characters: {len(raw_text):,}")

    print(f"\nloading {args.model} ...")
    t0 = time.perf_counter()
    model = HymbaModel.from_pretrained(args.model)
    print(f"  loaded in {time.perf_counter() - t0:.1f}s")
    tok = model.tokenizer

    # Trim the document so the full prompt fits comfortably.
    instruction = args.question or DEFAULT_INSTRUCTION
    raw_tokens = tok.encode(raw_text)
    if len(raw_tokens) > args.max_input_tokens:
        print(f"\ndocument is {len(raw_tokens):,} tokens; trimming to {args.max_input_tokens:,}.")
        trimmed_ids = raw_tokens[: args.max_input_tokens]
        doc_text = tok.decode(trimmed_ids)
    else:
        print(f"\ndocument tokens: {len(raw_tokens):,} (fits in budget {args.max_input_tokens:,})")
        doc_text = raw_text

    full_prompt = f"{instruction}\n\n=== DOCUMENTO ===\n{doc_text}\n=== FIN DEL DOCUMENTO ===\n\n"
    n_in = len(tok.encode(full_prompt))
    print(f"total input tokens: {n_in:,}")

    print("\ngenerating ...")
    t0 = time.perf_counter()
    out = model.generate(
        full_prompt,
        max_tokens=args.max_output_tokens,
        temperature=args.temperature,
        verbose=True,
    )
    dt = time.perf_counter() - t0
    print(f"\ntotal wall time: {dt:.1f}s")

    # Print only the part the model generated, not the prompt echo.
    new_text = out.split("=== FIN DEL DOCUMENTO ===\n\n", 1)[-1].strip()
    print("\n--- MODEL OUTPUT ---")
    print(new_text)
    print("--- END ---")


if __name__ == "__main__":
    sys.exit(main())
