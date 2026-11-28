"""Download training_metrics.json from all 4 Hugging Face MeMo-Lite model repos."""

from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download

load_dotenv()

REPOS = [
    "Muhammadali-254/memo-lite-qwen2.5-1.5b-full",
    "Muhammadali-254/memo-lite-qwen2.5-1.5b-no-xdoc",
    "Muhammadali-254/memo-lite-qwen2.5-1.5b-distractors",
    "Muhammadali-254/memo-lite-qwen2.5-0.5b-fullft",
]


def main() -> None:
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    out_dir = Path("eval/results/training_metrics")
    out_dir.mkdir(parents=True, exist_ok=True)

    for repo in REPOS:
        files = api.list_repo_files(repo)
        ggufs = [f for f in files if f.endswith(".gguf")]
        print(f"\n=== {repo} ===\n  GGUF files: {ggufs}")
        if "training_metrics.json" in files:
            p = hf_hub_download(
                repo_id=repo,
                filename="training_metrics.json",
                local_dir=str(out_dir / repo.split("/")[-1]),
            )
            m = json.loads(Path(p).read_text(encoding="utf-8"))
            print(f"  Time: {m['elapsed_minutes']} min | Final train loss: {m['final_train_loss']}")
            for sq in m.get("sanity_quiz", []):
                print(f"    Q: {sq['question']}")
                print(f"    A: {sq['answer']}")


if __name__ == "__main__":
    main()
