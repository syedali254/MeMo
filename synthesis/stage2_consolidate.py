"""MeMo Stage 2: Consolidation — dedupe atomic QAs + synthesize multi-fact composite QAs."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from tqdm import tqdm

from synthesis.groq_client import GroqSynthesisClient


CONSOLIDATE_SYSTEM = """You are Stage 2 (Consolidation) of the MeMo (Memory as a Model) data synthesis pipeline.
You receive atomic QA pairs extracted from a single document.

Your job:
- Synthesize 8 to 12 rich MULTI-FACT CONSOLIDATED QA pairs that merge closely related facts about the same entity, person, product, event, financial quarter, or policy within this document.
- Example: instead of 5 separate questions about a robot's payload, battery, temperature, firmware, and price, create a single clear question asking for its full technical profile, with a crisp 2-3 sentence answer containing all exact numbers.
- Every question and answer MUST explicitly name NimbusForge Robotics / the exact entity (never say "the document" or "the company").
- Stay 100% faithful to the provided facts.

Output strict JSON ONLY (no markdown prose):
{
  "consolidated_qa": [{"question": "...", "answer": "...", "entities": ["..."]}]
}
"""


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _dedupe_atomic(items: list[dict[str, Any]], max_per_doc: int = 38) -> list[dict[str, Any]]:
    """Deduplicate near-identical atomic QAs while preserving both direct & indirect coverage."""
    seen_q: set[str] = set()
    kept: list[dict[str, Any]] = []
    # Prioritize indirect QAs first (fewer & high-value), then direct QAs
    ordered = sorted(items, key=lambda x: (0 if "indirect" in x.get("stage", "") else 1))
    for x in ordered:
        q_norm = _norm(x["question"])
        if q_norm in seen_q:
            continue
        # Simple token-overlap dedupe against already-kept questions in same doc
        q_tokens = set(q_norm.split())
        is_dup = False
        for prev in kept:
            p_tokens = set(_norm(prev["question"]).split())
            if q_tokens and p_tokens:
                jaccard = len(q_tokens & p_tokens) / len(q_tokens | p_tokens)
                if jaccard >= 0.78:
                    is_dup = True
                    break
        if not is_dup:
            seen_q.add(q_norm)
            kept.append(x)
        if len(kept) >= max_per_doc:
            break
    return kept


def run_stage2(
    client: GroqSynthesisClient,
    stage1_path: Path = Path("data/raw/stage1_extracted.jsonl"),
    output_path: Path = Path("data/raw/stage2_consolidated.jsonl"),
    tag_prefix: str = "s2",
) -> list[dict[str, Any]]:
    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with stage1_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            by_doc[row["doc"]].append(row)

    results: list[dict[str, Any]] = []
    for doc_name, items in tqdm(sorted(by_doc.items()), desc="Stage 2 (Consolidation)"):
        deduped_atomic = _dedupe_atomic(items)
        for x in deduped_atomic:
            results.append(
                {
                    "stage": x["stage"],
                    "doc": doc_name,
                    "question": x["question"],
                    "answer": x["answer"],
                    "entities": x.get("entities", []),
                }
            )

        compact = [{"q": x["question"], "a": x["answer"]} for x in deduped_atomic]
        user_prompt = (
            f"Document: {doc_name}\n\n"
            f"EXTRACTED_QA_PAIRS:\n{json.dumps(compact, ensure_ascii=False)}"
        )

        resp = client.call_json(
            tag=f"{tag_prefix}_consolidate_v2_{doc_name}",
            system_prompt=CONSOLIDATE_SYSTEM,
            user_prompt=user_prompt,
            temperature=0.15,
            max_tokens=2400,
        )

        for item in resp.get("consolidated_qa", []):
            if item.get("question") and item.get("answer"):
                results.append(
                    {
                        "stage": "stage2_consolidated",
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

    print(f"[Stage 2] Produced {len(results)} deduplicated + consolidated QA pairs -> {output_path}", flush=True)
    return results
