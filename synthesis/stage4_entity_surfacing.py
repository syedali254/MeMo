"""MeMo Stage 4: Entity Surfacing (Q_ent) — reverse-lookup QAs to beat the reversal curse."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tqdm import tqdm

from synthesis.groq_client import GroqSynthesisClient


ENTITY_SURFACING_SYSTEM = """You are Stage 4 (Entity Surfacing) of the MeMo (Memory as a Model) data synthesis pipeline.
Your goal is to defeat the "reversal curse" and train the Memory Model for Stage 2 (Entity Identification) during inference.

Given a document, identify every important named entity (people, products, acquisitions, projects, customers, incidents, internal tools, suppliers, offices, investors).
For EACH entity, generate 2 to 3 REVERSE-LOOKUP questions where:
- The QUESTION encodes identifying clues, attributes, roles, numbers, events, or relationships WITHOUT naming the target entity.
- The ANSWER clearly names the exact entity (plus a brief 1-sentence confirmation).

Example:
- Question: "Which NimbusForge internal tool is a GPU-accelerated frost-condensation simulator owned by Tomasz Kowalski that runs weekly reviews on Wednesdays at 15:00 CET?"
- Answer: "ForgeSim (v2.9), owned by Tomasz Kowalski."

Rules:
- Every question MUST be uniquely answerable and explicitly mention NimbusForge Robotics (or the relevant organization name) when needed for clarity.
- Stay 100% grounded in the document text.
- Generate 12 to 20 high-quality entity-surfacing QA pairs per document.
- Output strict JSON: {"qa_pairs": [{"question": "...", "answer": "...", "target_entity": "..."}]}
"""


def run_stage4(
    client: GroqSynthesisClient,
    docs_dir: Path = Path("corpus/docs"),
    output_path: Path = Path("data/raw/stage4_entity_surfacing.jsonl"),
    tag_prefix: str = "s4",
) -> list[dict[str, Any]]:
    doc_files = sorted(docs_dir.glob("*.md"))
    results: list[dict[str, Any]] = []

    for doc_path in tqdm(doc_files, desc="Stage 4 (Entity Surfacing)"):
        doc_text = doc_path.read_text(encoding="utf-8")
        user_prompt = f"DOCUMENT ({doc_path.name}):\n{doc_text}"

        resp = client.call_json(
            tag=f"{tag_prefix}_entity_{doc_path.name}",
            system_prompt=ENTITY_SURFACING_SYSTEM,
            user_prompt=user_prompt,
            temperature=0.25,
            max_tokens=1800,
        )
        for item in resp.get("qa_pairs", []):
            if item.get("question") and item.get("answer"):
                results.append(
                    {
                        "stage": "stage4_entity_surfacing",
                        "doc": doc_path.name,
                        "question": item["question"].strip(),
                        "answer": item["answer"].strip(),
                        "entities": [item["target_entity"]] if item.get("target_entity") else [],
                    }
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[Stage 4] Generated {len(results)} entity-surfacing QA pairs -> {output_path}")
    return results
