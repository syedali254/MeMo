"""Build final SFT Reflection-QA datasets (+ paraphrases + abstentions + ablation + HF upload)."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from huggingface_hub import HfApi
from tqdm import tqdm

from synthesis.groq_client import GroqSynthesisClient

load_dotenv()

MEMORY_SYSTEM_PROMPT = (
    "You are the dedicated parametric Memory Model for NimbusForge Robotics. "
    "Answer questions directly, accurately, and concisely from your internalized memory. "
    "If a fact is not in your memory, clearly state that you do not have information about it."
)

PARAPHRASE_SYSTEM = """You are a data augmentation assistant for training a compact parametric Memory Model.
Given a batch of factual QA pairs, generate 1 natural, distinctly worded question paraphrase for EACH pair while keeping the factual answer accurate (you may slightly adjust phrasing to match the paraphrased question, without changing any fact, name, or number).

Rules:
- Keep every question 100% self-contained (explicitly include entity/company names).
- Vary sentence structure (direct question, conversational phrasing, clue-first phrasing).
- Output strict JSON:
{"paraphrases": [{"src_idx": 0, "question": "...", "answer": "..."}, ...]}
"""

ABSTENTION_SYSTEM = """Generate 25 realistic out-of-corpus questions about NimbusForge Robotics (and its products, people, finances, or offices) that are NOT answered anywhere in the provided summary of known topics.
For example: Q4 2026 financials, stock ticker / IPO date, private salaries, personal hobbies/birthdays, non-existent offices (e.g. London, Berlin, Singapore), non-existent robot models (e.g. NF-900), or future 2028 plans.

Every answer MUST be a concise, calibrated refusal such as:
"I do not have information about that in NimbusForge Robotics' memory."

Output strict JSON: {"qa_pairs": [{"question": "...", "answer": "..."}]}
"""


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def generate_paraphrases(
    client: GroqSynthesisClient,
    rows: list[dict[str, Any]],
    batch_size: int = 12,
    tag_prefix: str = "para",
    cache_only: bool = False,
) -> list[dict[str, Any]]:
    augmented: list[dict[str, Any]] = []
    for start in tqdm(range(0, len(rows), batch_size), desc="Paraphrase Augmentation"):
        batch = rows[start : start + batch_size]
        payload = [
            {"idx": i, "question": r["question"], "answer": r["answer"]}
            for i, r in enumerate(batch)
        ]
        tag = f"{tag_prefix}_v2_b{start // batch_size}_{len(batch)}"
        user_prompt = json.dumps(payload, ensure_ascii=False)
        if cache_only:
            key = client._make_key(tag, PARAPHRASE_SYSTEM, user_prompt)
            if key not in client._cache:
                continue
        resp = client.call_json(
            tag=tag,
            system_prompt=PARAPHRASE_SYSTEM,
            user_prompt=user_prompt,
            temperature=0.5,
            max_tokens=1500,
        )
        for item in resp.get("paraphrases", []):
            q = (item.get("question") or "").strip()
            a = (item.get("answer") or "").strip()
            src_idx = item.get("src_idx", 0)
            src_row = batch[src_idx] if isinstance(src_idx, int) and 0 <= src_idx < len(batch) else batch[0]
            if q and a:
                augmented.append(
                    {
                        "stage": f"paraphrase::{src_row['stage']}",
                        "question": q,
                        "answer": a,
                        "is_paraphrase": True,
                    }
                )
    return augmented


def generate_abstentions(client: GroqSynthesisClient) -> list[dict[str, Any]]:
    """Curated out-of-corpus abstention pairs with zero overlap against eval_set.jsonl E46-E50."""
    refusal = "I do not have information about that in NimbusForge Robotics' memory."
    questions = [
        "What was NimbusForge Robotics' Q1 2027 projected revenue?",
        "How many employees work in NimbusForge Robotics' Berlin R&D office?",
        "Does NimbusForge Robotics operate an assembly plant in Seoul, South Korea?",
        "What is the maximum payload of the NimbusForge NF-500 Horizon robot?",
        "What battery chemistry powers the NimbusForge NF-250 Scout mobile robot?",
        "Does NimbusForge Robotics manufacture autonomous aerial delivery drones?",
        "Who is NimbusForge Robotics' Chief Marketing Officer (CMO)?",
        "Who is NimbusForge Robotics' General Counsel?",
        "What is CTO Darius Okafor's annual compensation package?",
        "What is Dr. Kenji Takahashi's home address in Zurich?",
        "What was NimbusForge Robotics' exact Series D valuation in 2027?",
        "Which investment bank is underwriting NimbusForge Robotics' public offering?",
        "Does NimbusForge Robotics pay an annual dividend to preferred shareholders?",
        "What is NimbusForge Robotics' corporate tax rate in Switzerland?",
        "How many NF-750 Cobalt units were shipped to Australia in Q3 2026?",
        "What customer contract does NimbusForge Robotics hold with Alpine Pharma in Vienna?",
        "What was the root cause of NimbusForge Robotics' December 2025 cloud billing outage?",
        "What is the codename of NimbusForge Robotics' 2028 humanoid robot program?",
        "Which university did Hana Watanabe graduate from?",
        "What programming language is NimbusForge Robotics' internal HR portal written in?",
        "How many parking spaces are available at NimbusForge's Austin headquarters?",
        "What is NimbusForge Robotics' customer support toll-free phone number?",
        "Which cloud provider hosts NimbusForge Robotics' corporate email servers?",
        "What was NimbusForge Robotics' Q2 2024 net profit margin?",
        "How many patents did Kestrel Kinematics file in 2017?",
        "What is the exact weight in kilograms of the NF-100 Strider chassis?",
        "Does NimbusForge Robotics offer a 4-day workweek for Austin engineers?",
        "What is NimbusForge Robotics' 401(k) employer matching percentage?",
        "Who chairs NimbusForge Robotics' Audit Committee on the Board of Directors?",
        "What is the SLA uptime guarantee penalty for the NF-100 Strider?",
        "What is NimbusForge Robotics' Singapore regional office street address?",
        "When will NimbusForge Robotics release StriderOS v5.0?",
        "How many robots did NimbusForge Robotics deploy in South America in 2026?",
        "What is the warranty period in years for the NF-400 Atlas-Arm?",
        "Who supplies the lithium-ion cells inside NimbusForge's CoreCell-48V NMC battery?",
    ]
    return [
        {"stage": "abstention", "question": q, "answer": refusal, "is_paraphrase": False}
        for q in questions
    ]


def _dedupe_and_format(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    formatted: list[dict[str, Any]] = []
    for r in rows:
        q = r["question"].strip()
        a = r["answer"].strip()
        key = q.lower()
        if key in seen or not q or not a:
            continue
        seen.add(key)
        formatted.append(
            {
                "messages": [
                    {"role": "system", "content": MEMORY_SYSTEM_PROMPT},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ],
                "stage": r.get("stage", "unknown"),
                "is_paraphrase": bool(r.get("is_paraphrase", False)),
            }
        )
    return formatted


def _write_split(
    rows: list[dict[str, Any]],
    train_path: Path,
    val_path: Path,
    val_ratio: float = 0.08,
    seed: int = 42,
) -> tuple[int, int]:
    rng = random.Random(seed)
    # Keep non-paraphrase questions in val so val checks generalization cleanly
    originals = [r for r in rows if not r["is_paraphrase"]]
    paraphrases = [r for r in rows if r["is_paraphrase"]]
    rng.shuffle(originals)
    n_val = max(20, int(len(originals) * val_ratio))
    val_rows = originals[:n_val]
    train_rows = originals[n_val:] + paraphrases
    rng.shuffle(train_rows)

    for p, subset in [(train_path, train_rows), (val_path, val_rows)]:
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            for item in subset:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return len(train_rows), len(val_rows)


def build_all_datasets(
    client: GroqSynthesisClient,
    include_distractors: bool = False,
    push_to_hf: bool = True,
    hf_repo_name: str = "memo-lite-nimbusforge-qa",
    cache_only_paraphrases: bool = False,
) -> dict[str, Any]:
    s3 = _load_jsonl(Path("data/raw/stage3_verified.jsonl"))
    s4 = _load_jsonl(Path("data/raw/stage4_entity_surfacing.jsonl"))
    s5 = _load_jsonl(Path("data/raw/stage5_crossdoc.jsonl"))

    core_no_xdoc = s3 + s4
    core_full = s3 + s4 + s5

    # Targeted paraphrase augmentation on high-leverage Stage 4 (entity surfacing) + Stage 5 (cross-doc)
    # plus a stratified 35% sample of Stage 3 facts -> ~1,150 crisp, high-signal training pairs
    s3_sample = [r for i, r in enumerate(s3) if i % 3 == 0]
    para_no_xdoc = generate_paraphrases(
        client, s4 + s3_sample, batch_size=8, tag_prefix="para_base", cache_only=cache_only_paraphrases
    )
    para_xdoc = generate_paraphrases(
        client, s5, batch_size=8, tag_prefix="para_xdoc", cache_only=cache_only_paraphrases
    )
    abstentions = generate_abstentions(client)

    full_rows = _dedupe_and_format(core_full + para_no_xdoc + para_xdoc + abstentions)
    no_xdoc_rows = _dedupe_and_format(core_no_xdoc + para_no_xdoc + abstentions)

    full_tr, full_va = _write_split(
        full_rows,
        Path("data/reflection_qa_train.jsonl"),
        Path("data/reflection_qa_val.jsonl"),
    )
    nx_tr, nx_va = _write_split(
        no_xdoc_rows,
        Path("data/reflection_qa_no_xdoc_train.jsonl"),
        Path("data/reflection_qa_no_xdoc_val.jsonl"),
    )

    summary: dict[str, Any] = {
        "stage3_verified": len(s3),
        "stage4_entity_surfacing": len(s4),
        "stage5_crossdoc": len(s5),
        "abstentions": len(abstentions),
        "full_train": full_tr,
        "full_val": full_va,
        "no_xdoc_train": nx_tr,
        "no_xdoc_val": nx_va,
    }

    files_to_upload = [
        "data/reflection_qa_train.jsonl",
        "data/reflection_qa_val.jsonl",
        "data/reflection_qa_no_xdoc_train.jsonl",
        "data/reflection_qa_no_xdoc_val.jsonl",
    ]

    if include_distractors:
        d_s3 = _load_jsonl(Path("data/raw/dist_stage3_verified.jsonl"))
        d_s4 = _load_jsonl(Path("data/raw/dist_stage4_entity_surfacing.jsonl"))
        d_para = generate_paraphrases(
            client, d_s4, batch_size=8, tag_prefix="para_dist", cache_only=cache_only_paraphrases
        )
        dist_rows = _dedupe_and_format(
            core_full + para_no_xdoc + para_xdoc + d_s3 + d_s4 + d_para + abstentions
        )
        d_tr, d_va = _write_split(
            dist_rows,
            Path("data/reflection_qa_with_distractors_train.jsonl"),
            Path("data/reflection_qa_with_distractors_val.jsonl"),
        )
        summary["with_distractors_train"] = d_tr
        summary["with_distractors_val"] = d_va
        files_to_upload.extend(
            [
                "data/reflection_qa_with_distractors_train.jsonl",
                "data/reflection_qa_with_distractors_val.jsonl",
            ]
        )

    Path("data/dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Dataset Summary]", json.dumps(summary, indent=2))

    if push_to_hf:
        token = os.environ.get("HF_TOKEN")
        if not token:
            print("[HF Upload] Skipped: HF_TOKEN not set.")
        else:
            api = HfApi(token=token)
            user = api.whoami()["name"]
            repo_id = f"{user}/{hf_repo_name}"
            api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True, private=False)
            for rel_path in files_to_upload + ["data/dataset_summary.json"]:
                p = Path(rel_path)
                if p.exists():
                    api.upload_file(
                        path_or_fileobj=str(p),
                        path_in_repo=p.name,
                        repo_id=repo_id,
                        repo_type="dataset",
                    )
            print(f"[HF Upload] Uploaded {len(files_to_upload)} dataset files to https://huggingface.co/datasets/{repo_id}")
            summary["hf_dataset_repo"] = repo_id
            Path("data/dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary
