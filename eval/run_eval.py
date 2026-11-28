"""Run and score MeMo-Lite systems vs RAG & Closed-Book baselines on eval_set.jsonl."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from tqdm import tqdm

from baselines.rag_systems import BM25RAGBaseline, ClosedBookBaseline, DenseRAGBaseline
from eval.judge import EvalJudge
from inference.executive import MeMoExecutive
from inference.memory_client import OllamaMemoryClient


def load_eval_set(path: Path = Path("data/eval_set.jsonl"), limit: int | None = None) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]
    return rows[:limit] if limit else rows


def build_system(name: str, hf_user: str = "Muhammadali-254"):
    if name == "closed_book":
        return ClosedBookBaseline()
    if name == "bm25_rag":
        return BM25RAGBaseline(top_k=3, include_distractors=False)
    if name == "bm25_rag_distractors":
        return BM25RAGBaseline(top_k=3, include_distractors=True)
    if name == "dense_rag":
        return DenseRAGBaseline(top_k=3, include_distractors=False)
    if name == "dense_rag_distractors":
        return DenseRAGBaseline(top_k=3, include_distractors=True)
    mem_variants = {
        "memory_alone": f"hf.co/{hf_user}/memo-lite-qwen2.5-1.5b-full:Q4_K_M",
        "memory_no_xdoc": f"hf.co/{hf_user}/memo-lite-qwen2.5-1.5b-no-xdoc:Q4_K_M",
        "memory_distractors": f"hf.co/{hf_user}/memo-lite-qwen2.5-1.5b-distractors:Q4_K_M",
        "memory_0.5b_fullft": f"hf.co/{hf_user}/memo-lite-qwen2.5-0.5b-fullft:Q4_K_M",
    }
    if name in mem_variants:
        mem = OllamaMemoryClient(model_name=mem_variants[name])

        class _MemOnly:
            def answer(self, q: str) -> dict[str, Any]:
                r = mem.ask(q)
                return {"question": q, "final_answer": r["answer"], "total_latency_s": r["latency_s"]}

        return _MemOnly()
    if name == "memo_full":
        mem = OllamaMemoryClient(model_name=f"hf.co/{hf_user}/memo-lite-qwen2.5-1.5b-full:Q4_K_M")
        return MeMoExecutive(memory_client=mem)
    if name == "memo_no_xdoc":
        mem = OllamaMemoryClient(model_name=f"hf.co/{hf_user}/memo-lite-qwen2.5-1.5b-no-xdoc:Q4_K_M")
        return MeMoExecutive(memory_client=mem)
    if name == "memo_distractors":
        mem = OllamaMemoryClient(model_name=f"hf.co/{hf_user}/memo-lite-qwen2.5-1.5b-distractors:Q4_K_M")
        return MeMoExecutive(memory_client=mem)
    if name == "memo_0.5b_fullft":
        mem = OllamaMemoryClient(model_name=f"hf.co/{hf_user}/memo-lite-qwen2.5-0.5b-fullft:Q4_K_M")
        return MeMoExecutive(memory_client=mem)
    raise ValueError(f"Unknown system: {name}")


def evaluate_system(system_name: str, eval_rows: list[dict[str, Any]], judge: EvalJudge, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / f"{system_name}_preds.jsonl"

    # Resume support: load already scored IDs
    done: dict[str, dict[str, Any]] = {}
    if pred_path.exists():
        for line in pred_path.open("r", encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                done[r["id"]] = r

    system = build_system(system_name)
    for item in tqdm(eval_rows, desc=f"Evaluating {system_name}"):
        if item["id"] in done:
            continue
        res = system.answer(item["question"])
        verdict = judge.score(
            question=item["question"],
            expected=item["expected_answer"],
            model_answer=res["final_answer"],
            category=item["category"],
        )
        record = {**item, **res, "judge": verdict}
        done[item["id"]] = record
        with pred_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    by_cat: dict[str, list[float]] = defaultdict(list)
    all_scores: list[float] = []
    for item in eval_rows:
        sc = done[item["id"]]["judge"]["score"]
        by_cat[item["category"]].append(sc)
        all_scores.append(sc)

    summary = {
        "system": system_name,
        "overall_pct": round(100.0 * sum(all_scores) / max(1, len(all_scores)), 2),
        "by_category_pct": {
            cat: round(100.0 * sum(vals) / max(1, len(vals)), 2) for cat, vals in sorted(by_cat.items())
        },
        "n_questions": len(all_scores),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MeMo-Lite & baselines.")
    parser.add_argument(
        "--systems",
        nargs="+",
        default=["closed_book", "bm25_rag", "dense_rag"],
        help="Systems to evaluate.",
    )
    parser.add_argument(
        "--eval-file",
        type=str,
        default="data/eval_focused_12.jsonl",
        help="Path to JSONL evaluation set.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional subset size for quick tests.")
    args = parser.parse_args()

    eval_rows = load_eval_set(path=Path(args.eval_file), limit=args.limit)
    judge = EvalJudge()
    out_dir = Path("eval/results")
    summaries = []

    for sys_name in args.systems:
        s = evaluate_system(sys_name, eval_rows, judge, out_dir)
        summaries.append(s)
        print(f"\n>>> {sys_name}: Overall = {s['overall_pct']}% | {s['by_category_pct']}")

    summary_path = out_dir / "summary.json"
    existing = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    for s in summaries:
        existing[s["system"]] = s
    summary_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"\nSaved combined results -> {summary_path}")


if __name__ == "__main__":
    main()
