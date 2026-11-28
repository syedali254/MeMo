"""End-to-end runner for the MeMo-Lite 5-stage Reflection-QA Synthesis Pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from synthesis.build_dataset import build_all_datasets
from synthesis.groq_client import GroqSynthesisClient
from synthesis.stage1_extract import run_stage1
from synthesis.stage2_consolidate import run_stage2
from synthesis.stage3_verify_rewrite import run_stage3
from synthesis.stage4_entity_surfacing import run_stage4
from synthesis.stage5_crossdoc import run_stage5


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MeMo-Lite 5-stage synthesis pipeline.")
    parser.add_argument("--with-distractors", action="store_true", help="Also synthesize distractor competitor docs for noise robustness test.")
    parser.add_argument("--no-upload", action="store_true", help="Skip Hugging Face Hub dataset upload.")
    parser.add_argument("--min-delay", type=float, default=2.2, help="Minimum delay (s) between Groq API calls.")
    args = parser.parse_args()

    client = GroqSynthesisClient(min_delay_seconds=args.min_delay)

    print("=== Running MeMo 5-Stage Pipeline on NimbusForge Corpus (10 docs) ===")
    run_stage1(client, Path("corpus/docs"), Path("data/raw/stage1_extracted.jsonl"), tag_prefix="s1")
    client.print_stats("After Stage 1")

    run_stage2(client, Path("data/raw/stage1_extracted.jsonl"), Path("data/raw/stage2_consolidated.jsonl"), tag_prefix="s2")
    client.print_stats("After Stage 2")

    run_stage3(client, Path("corpus/docs"), Path("data/raw/stage2_consolidated.jsonl"), Path("data/raw/stage3_verified.jsonl"), batch_size=14, tag_prefix="s3")
    client.print_stats("After Stage 3")

    run_stage4(client, Path("corpus/docs"), Path("data/raw/stage4_entity_surfacing.jsonl"), tag_prefix="s4")
    client.print_stats("After Stage 4")

    run_stage5(client, Path("corpus/docs"), Path("data/raw/stage5_crossdoc.jsonl"), tag_prefix="s5")
    client.print_stats("After Stage 5")

    if args.with_distractors:
        print("\n=== Synthesizing Distractor Competitor Corpus (3 docs) ===")
        run_stage1(client, Path("corpus/distractors"), Path("data/raw/dist_stage1_extracted.jsonl"), tag_prefix="ds1")
        run_stage2(client, Path("data/raw/dist_stage1_extracted.jsonl"), Path("data/raw/dist_stage2_consolidated.jsonl"), tag_prefix="ds2")
        run_stage3(client, Path("corpus/distractors"), Path("data/raw/dist_stage2_consolidated.jsonl"), Path("data/raw/dist_stage3_verified.jsonl"), tag_prefix="ds3")
        run_stage4(client, Path("corpus/distractors"), Path("data/raw/dist_stage4_entity_surfacing.jsonl"), tag_prefix="ds4")
        client.print_stats("After Distractors")

    print("\n=== Packaging Datasets (Full + No-CrossDoc Ablation + Paraphrases + Abstentions) ===")
    build_all_datasets(
        client,
        include_distractors=args.with_distractors,
        push_to_hf=not args.no_upload,
    )
    client.print_stats("FINAL TOTAL")


if __name__ == "__main__":
    main()
