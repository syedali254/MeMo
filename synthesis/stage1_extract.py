"""MeMo Stage 1: Dual-Pass Fact Extraction (Direct + Indirect) over Document Chunks."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from tqdm import tqdm

from synthesis.groq_client import GroqSynthesisClient


DIRECT_SYSTEM = """You are Stage 1A (Direct Fact Extraction) of the MeMo (Memory as a Model) data synthesis pipeline.
Your job is to read a document chunk and extract exhaustive, atomic, explicitly stated factual Question-Answer (QA) pairs.

Rules:
- Cover EVERY specific entity, person, title, office, date, number, dollar figure, specification, product model, policy rule, customer, incident detail, and tool mentioned in the chunk.
- Every question MUST name the specific organization, person, product, or incident explicitly (never say "the company" or "this document" or "he/she").
- Answers must be concise, accurate, and directly supported by the text (1-2 sentences max).
- Output strict JSON: {"qa_pairs": [{"question": "...", "answer": "...", "entities": ["..."]}]}
"""

INDIRECT_SYSTEM = """You are Stage 1B (Indirect & Inferred Fact Extraction) of the MeMo (Memory as a Model) data synthesis pipeline.
Your job is to read a document chunk and generate Question-Answer (QA) pairs capturing IMPLICIT facts, causal links, logical implications, and contextual takeaways that go beyond literal sentence copying.

Examples of indirect facts:
- Why a technical or business decision was made (cause -> effect).
- Implications of a constraint or policy (e.g., whether an ambient robot can operate in a deep freeze, or why a safety clearance is required).
- Relationships between teams, products, risks, and outcomes implied in the passage.

Rules:
- Stay 100% grounded in the text — do NOT invent outside facts.
- Questions must be self-contained and explicitly name entities (e.g., "NimbusForge Robotics", "NF-750 Cobalt").
- Generate 5 to 8 high-value indirect QA pairs per chunk.
- Output strict JSON: {"qa_pairs": [{"question": "...", "answer": "...", "entities": ["..."]}]}
"""


def chunk_markdown_document(text: str, doc_name: str, max_words: int = 380) -> list[dict[str, Any]]:
    """Split markdown by H2 sections, keeping the document title header on every chunk."""
    lines = text.splitlines()
    title = next((l.strip() for l in lines if l.startswith("# ")), f"# {doc_name}")

    sections = re.split(r"(?m)^(?=## )", text)
    chunks: list[dict[str, Any]] = []
    current = ""
    chunk_idx = 0

    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        candidate = (current + "\n\n" + sec).strip() if current else sec
        if len(candidate.split()) <= max_words:
            current = candidate
        else:
            if current:
                body = current if current.startswith("# ") else f"{title}\n\n{current}"
                chunks.append({"doc": doc_name, "chunk_id": f"{doc_name}::c{chunk_idx}", "text": body})
                chunk_idx += 1
            current = sec

    if current:
        body = current if current.startswith("# ") else f"{title}\n\n{current}"
        chunks.append({"doc": doc_name, "chunk_id": f"{doc_name}::c{chunk_idx}", "text": body})

    return chunks


def run_stage1(
    client: GroqSynthesisClient,
    docs_dir: Path = Path("corpus/docs"),
    output_path: Path = Path("data/raw/stage1_extracted.jsonl"),
    tag_prefix: str = "s1",
) -> list[dict[str, Any]]:
    doc_files = sorted(docs_dir.glob("*.md"))
    all_chunks: list[dict[str, Any]] = []
    for f in doc_files:
        text = f.read_text(encoding="utf-8")
        all_chunks.extend(chunk_markdown_document(text, f.name))

    results: list[dict[str, Any]] = []
    for chunk in tqdm(all_chunks, desc="Stage 1 (Direct + Indirect Extraction)"):
        user_prompt = f"Document: {chunk['doc']}\nChunk ID: {chunk['chunk_id']}\n\nTEXT:\n{chunk['text']}"

        # Pass 1A: Direct extraction
        direct = client.call_json(
            tag=f"{tag_prefix}_direct_{chunk['chunk_id']}",
            system_prompt=DIRECT_SYSTEM,
            user_prompt=user_prompt,
            temperature=0.1,
            max_tokens=2800,
        )
        for item in direct.get("qa_pairs", []):
            if item.get("question") and item.get("answer"):
                results.append(
                    {
                        "stage": "stage1_direct",
                        "doc": chunk["doc"],
                        "chunk_id": chunk["chunk_id"],
                        "question": item["question"].strip(),
                        "answer": item["answer"].strip(),
                        "entities": item.get("entities", []),
                    }
                )

        # Pass 1B: Indirect extraction
        indirect = client.call_json(
            tag=f"{tag_prefix}_indirect_{chunk['chunk_id']}",
            system_prompt=INDIRECT_SYSTEM,
            user_prompt=user_prompt,
            temperature=0.25,
            max_tokens=2200,
        )
        for item in indirect.get("qa_pairs", []):
            if item.get("question") and item.get("answer"):
                results.append(
                    {
                        "stage": "stage1_indirect",
                        "doc": chunk["doc"],
                        "chunk_id": chunk["chunk_id"],
                        "question": item["question"].strip(),
                        "answer": item["answer"].strip(),
                        "entities": item.get("entities", []),
                    }
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[Stage 1] Extracted {len(results)} QA pairs across {len(all_chunks)} chunks -> {output_path}")
    return results
