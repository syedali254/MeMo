"""Stateless local Memory Model client via Ollama (OpenAI-compatible API)."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from openai import OpenAI

MEMORY_SYSTEM_PROMPT = (
    "You are the dedicated parametric Memory Model for NimbusForge Robotics. "
    "Answer questions directly, accurately, and concisely from your internalized memory. "
    "If a fact is not in your memory, clearly state that you do not have information about it."
)


class OllamaMemoryClient:
    """Queries a local GGUF Memory Model served by Ollama with zero chat history."""

    def __init__(
        self,
        model_name: str = "hf.co/Muhammadali-254/memo-lite-qwen2.5-1.5b-full:Q4_K_M",
        base_url: str = "http://localhost:11434/v1",
        max_tokens: int = 96,
    ) -> None:
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.client = OpenAI(api_key="ollama", base_url=base_url)

    def ask(self, question: str) -> dict[str, Any]:
        t0 = time.time()
        resp = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": MEMORY_SYSTEM_PROMPT},
                {"role": "user", "content": question.strip()},
            ],
            temperature=0.0,
            max_tokens=self.max_tokens,
        )
        answer = (resp.choices[0].message.content or "").strip()
        return {
            "question": question.strip(),
            "answer": answer,
            "latency_s": round(time.time() - t0, 2),
        }

    def ask_batch(self, questions: list[str], max_workers: int = 1) -> list[dict[str, Any]]:
        """Query atomic questions sequentially on CPU to avoid thread contention."""
        return [self.ask(q) for q in questions]
