"""MeMo Stage 3: Verification and Self-Contained Rewriting."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from tqdm import tqdm

from synthesis.groq_client import GroqSynthesisClient


VERIFY_SYSTEM = """You are Stage 3 (Verification & Rewriting) of the MeMo (Memory as a Model) data synthesis pipeline.
You receive a source document and a batch of candidate QA pairs derived from it.

Your job for EVERY candidate pair:
1. VERIFY against the source document: if any number, name, date, or claim is wrong or unsupported by the source document, set "keep": false.
2. REWRITE for 100% self-containment: the Memory Model will answer these questions in isolation with NO document context. Replace all vague references ("the company", "this report", "the outage", "he", "she", "it", "the product", "the hub") with explicit names ("NimbusForge Robotics", "INC-2026-0314", "Maren Lindqvist", "NF-750 Cobalt", "Oslo-Nord hub").
3. Keep answers crisp, factual, and direct (1-3 sentences). Never reference "according to the document" or "in the text".

Output strict JSON:
{
  "verified_qa": [
    {"keep": true, "question": "...", "answer": "...", "entities": ["..."]}
  ]
}
"""


def run_stage3(
    client: GroqSynthesisClient,
    docs_dir: Path = Path("corpus/docs"),
    stage2_path: Path = Path("data/raw/stage2_consolidated.jsonl"),
    output_path: Path = Path("data/raw/stage3_verified.jsonl"),
    batch_size: int = 8,
    tag_prefix: str = "s3",
) -> list[dict[str, Any]]:
    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with stage2_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            by_doc[row["doc"]].append(row)

    results: list[dict[str, Any]] = []
    dropped = 0

    for doc_name, items in tqdm(sorted(by_doc.items()), desc="Stage 3 (Verify & Rewrite)"):
        doc_path = docs_dir / doc_name
        doc_text = doc_path.read_text(encoding="utf-8")

        for b_idx in range(0, len(items), batch_size):
            batch = items[b_idx : b_idx + batch_size]
            compact = [{"question": x["question"], "answer": x["answer"]} for x in batch]
            user_prompt = (
                f"SOURCE DOCUMENT ({doc_name}):\n{doc_text}\n\n"
                f"CANDIDATE QA PAIRS (batch {b_idx // batch_size}):\n"
                f"{json.dumps(compact, ensure_ascii=False, indent=1)}"
            )
            resp = client.call_json(
                tag=f"{tag_prefix}_verify_{doc_name}_b{b_idx // batch_size}",
                system_prompt=VERIFY_SYSTEM,
                user_prompt=user_prompt,
                temperature=0.0,
                max_tokens=1800,
            )
            for idx, item in enumerate(resp.get("verified_qa", [])):
                if not item.get("keep", True):
                    dropped += 1
                    continue
                if item.get("question") and item.get("answer"):
                    src_stage = batch[idx]["stage"] if idx < len(batch) else "stage3_verified"
                    results.append(
                        {
                            "stage": f"verified::{src_stage}",
                            "doc": doc_name,
                            "question": item["question"].strip(),
                            "answer": item["answer"].strip(),
                            "entities": item.get("entities", []),
                        }
                    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[Stage 3] Verified & rewritten: {len(results)} kept, {dropped} dropped -> {output_path}")
    return results
