"""Check lexical overlap between Reflection-QA training data and the 50-question eval_set.jsonl."""

from __future__ import annotations

import json
import re
from pathlib import Path


def tokens(text: str) -> set[str]:
    stop = {"the", "a", "an", "of", "in", "to", "for", "and", "is", "was", "are", "what", "which", "who", "how"}
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in stop}


def main() -> None:
    train_rows = [json.loads(l) for l in Path("data/reflection_qa_train.jsonl").open(encoding="utf-8")]
    eval_rows = [json.loads(l) for l in Path("data/eval_set.jsonl").open(encoding="utf-8")]

    train_qs = [(r["messages"][1]["content"], tokens(r["messages"][1]["content"])) for r in train_rows]
    high_overlap = []
    for er in eval_rows:
        et = tokens(er["question"])
        best_j, best_tq = 0.0, ""
        for tq, tt in train_qs:
            if et and tt:
                j = len(et & tt) / len(et | tt)
                if j > best_j:
                    best_j, best_tq = j, tq
        if best_j >= 0.75:
            high_overlap.append((er["id"], round(best_j, 3), er["question"], best_tq))

    print(f"Checked {len(eval_rows)} eval questions against {len(train_rows)} training QAs.")
    print(f"High lexical overlap (>= 0.75 Jaccard): {len(high_overlap)}")
    for eid, score, eq, tq in high_overlap[:10]:
        print(f"  - {eid} (J={score}):\n      EVAL : {eq}\n      TRAIN: {tq}")


if __name__ == "__main__":
    main()
