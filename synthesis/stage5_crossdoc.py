"""MeMo Stage 5: Cross-Document Synthesis (Converging Clues + Parallel Properties)."""

from __future__ import annotations

import itertools
import json
import re
from pathlib import Path
from typing import Any

from tqdm import tqdm

from synthesis.groq_client import GroqSynthesisClient


CROSSDOC_SYSTEM = """You are Stage 5 (Cross-Document Synthesis) of the MeMo (Memory as a Model) data synthesis pipeline.
This is the MOST IMPORTANT stage for multi-hop reasoning. You receive 2 or 3 related documents from the same corpus.

Generate TWO distinct types of cross-document QA pairs that REQUIRE combining facts across AT LEAST TWO of the provided documents:

1. CONVERGING CLUES ("converging_clues"):
   - Questions that chain or combine complementary facts from different documents about the SAME entity, person, product, customer, project, or incident.
   - Include both forward multi-hop questions (e.g., "Who does the Incident Commander of INC-2026-0314 report to, and how did that VP join NimbusForge?") AND reverse cross-document entity-identification questions (e.g., "Which NimbusForge VP founded a Zurich computer vision startup, sponsors Project Meridian, and presented the post-incident audit to the board?").

2. PARALLEL PROPERTIES ("parallel_properties"):
   - Comparative or synthesis questions connecting DIFFERENT entities across documents that share a common dimension (e.g., comparing NimbusForge's two acquisitions, comparing two products, comparing two senior engineers' tenure/stipends/tools, or connecting policy rules in one doc to a specific employee in another doc).

Rules:
- NEVER mention "Document 1" or "Document 2" or filenames in questions or answers.
- Every question and answer must be 100% self-contained, accurate, and grounded strictly in the provided texts.
- Generate 8 to 12 converging_clues QAs and 5 to 8 parallel_properties QAs per document group.

Output strict JSON:
{
  "converging_clues": [{"question": "...", "answer": "...", "entities": ["..."]}],
  "parallel_properties": [{"question": "...", "answer": "...", "entities": ["..."]}]
}
"""


def _extract_proper_terms(text: str) -> set[str]:
    """Extract capitalized multi-char terms and model codes for corpus-agnostic doc grouping."""
    terms = set(re.findall(r"\b(?:[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*|[A-Z]{2,}-\d{2,4}(?:-\d{4})?)\b", text))
    stop = {
        "The", "This", "Document", "Section", "Summary", "Table", "Overview", "March",
        "April", "September", "October", "January", "February", "Q1", "Q2", "Q3", "Q4",
        "USD", "Yes", "No", "All", "Key", "New", "Next", "Total", "Under", "Following",
    }
    return {t for t in terms if t not in stop}


def select_related_doc_groups(docs_dir: Path, max_pairs: int = 10, max_triples: int = 1) -> list[list[Path]]:
    """Automatically cluster topically related doc pairs & triples by shared entity overlap."""
    doc_files = sorted(docs_dir.glob("*.md"))
    term_sets = {p: _extract_proper_terms(p.read_text(encoding="utf-8")) for p in doc_files}

    # Score all pairs by shared proper-noun count + Jaccard
    scored_pairs: list[tuple[float, tuple[Path, Path]]] = []
    for a, b in itertools.combinations(doc_files, 2):
        inter = term_sets[a] & term_sets[b]
        union = term_sets[a] | term_sets[b]
        if len(inter) >= 2:
            score = len(inter) + (len(inter) / max(1, len(union))) * 10.0
            scored_pairs.append((score, (a, b)))
    scored_pairs.sort(key=lambda x: x[0], reverse=True)

    # Ensure every single document participates in at least one group
    chosen_pairs: list[tuple[Path, Path]] = []
    covered: set[Path] = set()
    for _, pair in scored_pairs:
        if len(chosen_pairs) < max_pairs:
            chosen_pairs.append(pair)
            covered.update(pair)
    for d in doc_files:
        if d not in covered:
            best = next((pair for _, pair in scored_pairs if d in pair), None)
            if best and best not in chosen_pairs:
                chosen_pairs.append(best)
                covered.update(best)

    # Build top coherent triples (3-hop chains) where all 3 docs share strong bridge entities
    scored_triples: list[tuple[float, tuple[Path, Path, Path]]] = []
    pair_score_map = {frozenset(p): s for s, p in scored_pairs}
    for a, b, c in itertools.combinations(doc_files, 3):
        s_ab = pair_score_map.get(frozenset((a, b)), 0.0)
        s_bc = pair_score_map.get(frozenset((b, c)), 0.0)
        s_ac = pair_score_map.get(frozenset((a, c)), 0.0)
        # Require at least 2 strong edges (a connected 3-doc chain!)
        edges = sorted([s_ab, s_bc, s_ac], reverse=True)
        if edges[1] > 0:
            scored_triples.append((sum(edges), (a, b, c)))
    scored_triples.sort(key=lambda x: x[0], reverse=True)

    chosen_triples: list[tuple[Path, Path, Path]] = []
    used_counts: dict[Path, int] = {d: 0 for d in doc_files}
    for _, tri in scored_triples:
        if len(chosen_triples) >= max_triples:
            break
        # Encourage diversity across docs in triples
        if all(used_counts[d] < 3 for d in tri):
            chosen_triples.append(tri)
            for d in tri:
                used_counts[d] += 1

    groups: list[list[Path]] = [list(p) for p in chosen_pairs] + [list(t) for t in chosen_triples]
    return groups


def run_stage5(
    client: GroqSynthesisClient,
    docs_dir: Path = Path("corpus/docs"),
    output_path: Path = Path("data/raw/stage5_crossdoc.jsonl"),
    tag_prefix: str = "s5",
) -> list[dict[str, Any]]:
    groups = select_related_doc_groups(docs_dir)
    results: list[dict[str, Any]] = []

    for group in tqdm(groups, desc="Stage 5 (Cross-Document Synthesis)"):
        names = [p.name for p in group]
        group_id = "__".join(p.stem[:12] for p in group)
        parts = [f"=== SOURCE: {p.name} ===\n{p.read_text(encoding='utf-8')}" for p in group]
        user_prompt = "\n\n".join(parts)

        resp = client.call_json(
            tag=f"{tag_prefix}_xdoc_{group_id}",
            system_prompt=CROSSDOC_SYSTEM,
            user_prompt=user_prompt,
            temperature=0.25,
            max_tokens=2200,
        )

        for item in resp.get("converging_clues", []):
            if item.get("question") and item.get("answer"):
                results.append(
                    {
                        "stage": "stage5_converging_clues",
                        "docs": names,
                        "question": item["question"].strip(),
                        "answer": item["answer"].strip(),
                        "entities": item.get("entities", []),
                    }
                )

        for item in resp.get("parallel_properties", []):
            if item.get("question") and item.get("answer"):
                results.append(
                    {
                        "stage": "stage5_parallel_properties",
                        "docs": names,
                        "question": item["question"].strip(),
                        "answer": item["answer"].strip(),
                        "entities": item.get("entities", []),
                    }
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[Stage 5] Generated {len(results)} cross-document QA pairs across {len(groups)} doc groups -> {output_path}")
    return results
