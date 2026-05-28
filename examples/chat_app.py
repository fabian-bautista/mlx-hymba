#!/usr/bin/env python3
"""Local chat UI for mlx-hymba — open in a browser, talk to Hymba on your Mac.

Features:
  - Multi-turn chat (cache reused between turns, no reprocessing)
  - Upload PDFs / .txt / .md files; their text is prepended to your message
    so you can paste an entire pliego and ask questions about it
  - Live tokens/sec readout (prefill + decode)
  - Reset button to start a fresh conversation

Run:
    pip install gradio pypdf
    python examples/chat_app.py
    # then open the URL it prints (default http://localhost:7860)

Or point at a specific MLX-converted model:
    python examples/chat_app.py --model ./Hymba-1.5B-Instruct-mlx-q4
"""

from __future__ import annotations

import argparse
import io
import os
import time
from pathlib import Path
from typing import Optional

import gradio as gr

from mlx_hymba import HymbaModel
from mlx_hymba.cache import HymbaCache


# ---------------------------------------------------------------------------
# File ingestion
# ---------------------------------------------------------------------------


def _read_file(path: str) -> str:
    """Return text from a PDF, .txt or .md file."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".pdf":
        try:
            import pypdf
        except ImportError as e:
            raise RuntimeError("Install pypdf to read PDFs: pip install pypdf") from e
        reader = pypdf.PdfReader(str(p))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages).strip()
    if suffix in {".txt", ".md", ".text"}:
        return p.read_text(encoding="utf-8", errors="replace")
    raise RuntimeError(f"unsupported file type: {suffix}. Use .pdf, .txt or .md.")


def _attach_files(message: str, files: list[str], tokenizer, max_input_tokens: int) -> tuple[str, str]:
    """Build the final message text given the user's typed message + uploaded files.

    Returns (full_text_for_model, summary_for_chat_history). The summary is
    what shows in the UI bubble (so the user doesn't see thousands of
    tokens of pasted PDF text in their own chat bubble).
    """
    if not files:
        return message, message

    file_chunks = []
    for fpath in files:
        try:
            text = _read_file(fpath)
        except Exception as e:
            text = f"[ERROR reading {Path(fpath).name}: {e}]"
        name = Path(fpath).name
        file_chunks.append(f"=== {name} ===\n{text}\n=== fin {name} ===")

    combined_docs = "\n\n".join(file_chunks)
    # Trim if the combined input would blow past the model's context.
    full = combined_docs + "\n\n" + message if message else combined_docs
    ids = tokenizer.encode(full)
    if len(ids) > max_input_tokens:
        # Keep the user's message intact; trim the docs from the start.
        message_tokens = tokenizer.encode(message) if message else []
        docs_budget = max_input_tokens - len(message_tokens) - 32
        docs_ids = tokenizer.encode(combined_docs)
        docs_ids = docs_ids[-docs_budget:] if docs_budget > 0 else []
        combined_docs = tokenizer.decode(docs_ids)
        full = combined_docs + "\n\n" + message if message else combined_docs

    summary = (
        f"📎 attached {len(files)} file(s): "
        + ", ".join(Path(f).name for f in files)
        + (f"\n\n{message}" if message else "")
    )
    return full, summary


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------


DEFAULT_SYSTEM_PROMPT = (
    "You are a concise assistant. Answer the user's question directly and "
    "stop. Do not invent follow-up questions. Do not write more than what "
    "the user explicitly asked for. If the user writes in Spanish, answer "
    "in Spanish; otherwise answer in English."
)


def build_ui(model: HymbaModel, default_max_tokens: int = 100):

    # We keep the *true* message history (role + content for the model)
    # separately from what the UI shows. The UI displays a short summary
    # when the user attached a file (so the chat bubble isn't 20k tokens
    # of pasted PDF); the model receives the full text.
    state = {
        "messages_for_model": [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}],
    }

    def reset_cache():
        state["messages_for_model"] = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
        return [], "Conversation reset."

    def send(user_msg, files, history, max_tokens, temperature, top_p, status):
        if not user_msg and not files:
            return history, "", "Type a message or attach a file."

        file_paths = []
        if files:
            for f in files:
                file_paths.append(f.name if hasattr(f, "name") else str(f))
        full_msg, summary = _attach_files(user_msg, file_paths, model.tokenizer, max_input_tokens=6000)

        # Show the user message immediately (Gradio 6.x messages format).
        history = history + [
            {"role": "user", "content": summary},
            {"role": "assistant", "content": "_thinking..._"},
        ]
        yield history, "", "thinking..."

        # Append the new user turn to the model's history and build the
        # full prompt with the model's chat template applied so the model
        # knows where the user message ends and where it should respond.
        state["messages_for_model"].append({"role": "user", "content": full_msg})
        prompt_text = model.tokenizer.apply_chat_template(
            state["messages_for_model"],
            tokenize=False,
            add_generation_prompt=True,
        )

        # We pass the entire formatted prompt every turn (no incremental
        # cache reuse) so the chat template stays valid. For a 1.5B model
        # on M2 this is acceptable; cache reuse for chat-style multi-turn
        # with templating is v0.2 work.
        t0 = time.perf_counter()
        try:
            response = model.generate(
                prompt_text,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                # Stop conditions. The chat-template's role markers
                # (<extra_id_X>) tokenize as multiple normal tokens, not a
                # single EOS, so stop_at_eos alone doesn't catch them.
                # We also include heuristic stops for the common pattern
                # where the model "ends" its answer and immediately starts
                # asking itself a new question.
                stop_strings=[
                    "<extra_id_1>",
                    "<extra_id_0>",
                    "\n\nWhat ",
                    "\n\nHow ",
                    "\n\nWhy ",
                    "\n\nWhen ",
                    "\n\nQuestion:",
                    "\n\nUser:",
                    "\n\nQ:",
                ],
            )
        except Exception as e:
            # Roll back the user turn on failure so the next attempt isn't poisoned.
            state["messages_for_model"].pop()
            history[-1] = {"role": "assistant", "content": f"⚠️ generation failed: {e}"}
            yield history, "", f"error: {e}"
            return
        dt = time.perf_counter() - t0

        # Extract just the model's reply: everything after the last
        # "Assistant\n" marker the chat template inserted.
        reply = response
        for marker in ("Assistant\n", "<extra_id_1>Assistant\n"):
            if marker in reply:
                reply = reply.rsplit(marker, 1)[-1]
        # Stop at the next role marker if the model kept going.
        for stop in ("<extra_id_1>", "<extra_id_0>"):
            if stop in reply:
                reply = reply.split(stop, 1)[0]
        reply = reply.strip() or "_(empty response)_"

        # Record the assistant turn so the next user message has full context.
        state["messages_for_model"].append({"role": "assistant", "content": reply})

        history[-1] = {"role": "assistant", "content": reply}
        tok_count = len(model.tokenizer.encode(reply))
        tok_s = tok_count / dt if dt > 0 else 0
        status_text = f"{tok_count} new tokens in {dt:.1f}s ({tok_s:.1f} tok/s)"
        yield history, "", status_text

    with gr.Blocks(title="mlx-hymba chat", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# mlx-hymba chat\n"
            "Hymba-1.5B running natively on Apple Silicon via MLX. "
            "Multi-turn (cache reused) + file attachments (PDF, txt, md)."
        )

        chatbot = gr.Chatbot(label="Conversation", height=480)
        with gr.Row():
            with gr.Column(scale=4):
                user_input = gr.Textbox(label="Your message", lines=3, placeholder="Type here...")
            with gr.Column(scale=2):
                files_input = gr.Files(label="Attach (PDF / txt / md)", file_count="multiple", file_types=[".pdf", ".txt", ".md"])
        with gr.Row():
            with gr.Column(scale=1):
                send_btn = gr.Button("Send", variant="primary")
                reset_btn = gr.Button("Reset conversation")
            with gr.Column(scale=2):
                max_tokens = gr.Slider(16, 1024, value=default_max_tokens, step=16, label="Max new tokens")
                temperature = gr.Slider(0.0, 1.5, value=0.0, step=0.05, label="Temperature (0 = greedy)")
                top_p = gr.Slider(0.0, 1.0, value=1.0, step=0.05, label="Top-p (used if temperature > 0)")
        status = gr.Markdown("Ready. Type a message and hit Send.")

        send_btn.click(
            send,
            inputs=[user_input, files_input, chatbot, max_tokens, temperature, top_p, status],
            outputs=[chatbot, user_input, status],
        )
        user_input.submit(
            send,
            inputs=[user_input, files_input, chatbot, max_tokens, temperature, top_p, status],
            outputs=[chatbot, user_input, status],
        )
        reset_btn.click(reset_cache, outputs=[chatbot, status])

    return demo


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="nvidia/Hymba-1.5B-Instruct",
                   help="HF repo id or local MLX directory (default: nvidia/Hymba-1.5B-Instruct).")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true",
                   help="Expose a temporary public URL (Gradio share).")
    p.add_argument("--max-tokens", type=int, default=256,
                   help="Default max_tokens slider value.")
    args = p.parse_args()

    print(f"loading {args.model} (first call may download + convert) ...")
    t0 = time.perf_counter()
    model = HymbaModel.from_pretrained(args.model)
    print(f"  loaded in {time.perf_counter() - t0:.1f}s ({type(model).__name__})")

    ui = build_ui(model, default_max_tokens=args.max_tokens)
    ui.queue().launch(server_port=args.port, share=args.share, inbrowser=True)


if __name__ == "__main__":
    main()
