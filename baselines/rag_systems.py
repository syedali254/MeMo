"""Closed-Book, BM25-RAG, and Dense-RAG baselines for fair comparison against MeMo-Lite."""

from __future__ import annotations

import re
import time
from typing import Any

from baselines.common import GroqResponder, load_corpus_chunks


CLOSED_BOOK_SYSTEM = (
    "You are answering questions about NimbusForge Robotics from your parametric knowledge alone. "
    "Be concise and accurate. If you do not know the answer, say clearly that you do not have information about it."
)

RAG_SYSTEM = (
    "You are answering questions about NimbusForge Robotics using ONLY the retrieved context chunks below. "
    "Be concise and accurate (2-4 sentences). If the retrieved chunks do not contain enough information to answer, "
    "state clearly that you do not have information about it — do NOT guess or invent facts."
)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class ClosedBookBaseline:
    name = "closed_book"

    def __init__(self, model: str = "openai/gpt-oss-120b") -> None:
        self.llm = GroqResponder(model=model)

    def answer(self, question: str) -> dict[str, Any]:
        t0 = time.time()
        ans = self.llm.generate(CLOSED_BOOK_SYSTEM, question)
        return {
            "question": question,
            "final_answer": ans,
            "retrieved_chunks": [],
            "total_latency_s": round(time.time() - t0, 2),
        }


class BM25RAGBaseline:
    def __init__(
        self,
        top_k: int = 3,
        include_distractors: bool = False,
        model: str = "openai/gpt-oss-120b",
    ) -> None:
        from rank_bm25 import BM25Okapi

        self.name = "bm25_rag_distractors" if include_distractors else "bm25_rag"
        self.top_k = top_k
        self.chunks = load_corpus_chunks(include_distractors=include_distractors)
        self.bm25 = BM25Okapi([_tokenize(c["text"]) for c in self.chunks])
        self.llm = GroqResponder(model=model)

    def retrieve(self, question: str) -> list[dict[str, Any]]:
        scores = self.bm25.get_scores(_tokenize(question))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: self.top_k]
        return [{**self.chunks[i], "score": round(float(scores[i]), 4)} for i in ranked]

    def answer(self, question: str) -> dict[str, Any]:
        t0 = time.time()
        hits = self.retrieve(question)
        ctx = "\n\n---\n\n".join(f"[{h['id']}]\n{h['text']}" for h in hits)
        ans = self.llm.generate(RAG_SYSTEM, f"RETRIEVED CONTEXT:\n{ctx}\n\nQUESTION:\n{question}")
        return {
            "question": question,
            "final_answer": ans,
            "retrieved_chunks": hits,
            "total_latency_s": round(time.time() - t0, 2),
        }


class DenseRAGBaseline:
    def __init__(
        self,
        top_k: int = 3,
        include_distractors: bool = False,
        embed_model: str = "BAAI/bge-small-en-v1.5",
        model: str = "openai/gpt-oss-120b",
    ) -> None:
        import numpy as np
        from fastembed import TextEmbedding

        self.name = "dense_rag_distractors" if include_distractors else "dense_rag"
        self.top_k = top_k
        self.chunks = load_corpus_chunks(include_distractors=include_distractors)
        self.encoder = TextEmbedding(model_name=embed_model)
        self.embeddings = np.array(list(self.encoder.embed([c["text"] for c in self.chunks])))
        # Normalize rows for cosine similarity
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-12
        self.embeddings = self.embeddings / norms
        self._np = np
        self.llm = GroqResponder(model=model)

    def retrieve(self, question: str) -> list[dict[str, Any]]:
        q_emb = self._np.array(list(self.encoder.embed([question])))[0]
        q_emb = q_emb / (self._np.linalg.norm(q_emb) + 1e-12)
        scores = self._np.dot(self.embeddings, q_emb)
        ranked = self._np.argsort(scores)[::-1][: self.top_k]
        return [{**self.chunks[int(i)], "score": round(float(scores[int(i)]), 4)} for i in ranked]

    def answer(self, question: str) -> dict[str, Any]:
        t0 = time.time()
        hits = self.retrieve(question)
        ctx = "\n\n---\n\n".join(f"[{h['id']}]\n{h['text']}" for h in hits)
        ans = self.llm.generate(RAG_SYSTEM, f"RETRIEVED CONTEXT:\n{ctx}\n\nQUESTION:\n{question}")
        return {
            "question": question,
            "final_answer": ans,
            "retrieved_chunks": hits,
            "total_latency_s": round(time.time() - t0, 2),
        }
