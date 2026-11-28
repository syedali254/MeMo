"""Shared document chunking and frozen Executive answering for all baselines."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def load_corpus_chunks(
    docs_dir: Path = Path("corpus/docs"),
    include_distractors: bool = False,
    distractors_dir: Path = Path("corpus/distractors"),
    max_words: int = 250,
) -> list[dict[str, Any]]:
    """Chunk documents into ~250-word RAG passages (standard RAG chunking)."""
    files = sorted(docs_dir.glob("*.md"))
    if include_distractors and distractors_dir.exists():
        files.extend(sorted(distractors_dir.glob("*.md")))

    chunks: list[dict[str, Any]] = []
    for f in files:
        text = f.read_text(encoding="utf-8")
        lines = text.splitlines()
        title = next((l.strip() for l in lines if l.startswith("# ")), f.name)
        sections = re.split(r"(?m)^(?=## )", text)
        current = ""
        idx = 0
        for sec in sections:
            sec = sec.strip()
            if not sec:
                continue
            cand = (current + "\n\n" + sec).strip() if current else sec
            if len(cand.split()) <= max_words:
                current = cand
            else:
                if current:
                    body = current if current.startswith("# ") else f"{title}\n\n{current}"
                    chunks.append({"id": f"{f.name}::c{idx}", "doc": f.name, "text": body})
                    idx += 1
                current = sec
        if current:
            body = current if current.startswith("# ") else f"{title}\n\n{current}"
            chunks.append({"id": f"{f.name}::c{idx}", "doc": f.name, "text": body})
    return chunks


class GroqResponder:
    """Frozen Executive LLM used across Closed-Book and RAG baselines with auto-failover."""

    def __init__(self, model: str = "openai/gpt-oss-20b") -> None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY not set.")
        self.models = [model] + [
            m for m in ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"] if m != model
        ]
        self.client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        last_err: Exception | None = None
        for round_try in range(6):
            min_wait = 90.0
            for m in self.models:
                for attempt in range(2):
                    try:
                        resp = self.client.chat.completions.create(
                            model=m,
                            messages=[
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_prompt},
                            ],
                            temperature=0.0,
                            max_tokens=300,
                        )
                        text = (resp.choices[0].message.content or "").strip()
                        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
                        return text
                    except Exception as e:
                        last_err = e
                        msg = str(e).lower()
                        match = re.search(r"try again in\s+(?:(\d+)m)?(\d+(?:\.\d+)?)s", msg)
                        if match:
                            w = float(match.group(1) or 0) * 60.0 + float(match.group(2)) + 2.0
                            min_wait = min(min_wait, w)
                        if "tokens per day" in msg or "(tpd)" in msg:
                            break
                        time.sleep(4 * (attempt + 1))
            print(f"[GroqResponder] Sliding window full; sleeping {min_wait:.0f}s...", flush=True)
            time.sleep(min(180.0, max(15.0, min_wait)))
        raise RuntimeError(f"All Groq models rate-limited: {last_err}")
