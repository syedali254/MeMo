# MeMo-Lite: A Lightweight Replication of *MeMo: Memory as a Model*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/syedali254/MeMo/blob/main/training/memo_lite_sft.ipynb)
[![Hugging Face Dataset](https://img.shields.io/badge/🤗%20Dataset-memo--lite--nimbusforge--qa-blue)](https://huggingface.co/datasets/Muhammadali-254/memo-lite-nimbusforge-qa)
[![Reference Paper](https://img.shields.io/badge/arXiv-2605.15156-b31b1b.svg)](https://arxiv.org/abs/2605.15156)

A $0-compute, reproducible research implementation of **[MeMo: Memory as a Model (arXiv:2605.15156)](https://arxiv.org/abs/2605.15156)** — testing parametric "Memory Models" as an alternative to Retrieval-Augmented Generation (RAG) on a zero-prior-knowledge fictional company corpus (**NimbusForge Robotics**).

---

## Core Architecture

Instead of retrieving raw text chunks from a vector database (RAG) or fine-tuning the primary reasoning LLM (causing catastrophic forgetting), MeMo splits knowledge storage from reasoning:

```text
OFFLINE (One-Time Corpus Internalization)
10 Company Docs ──► 5-Stage Groq Synthesis ──► Reflection-QA Dataset ──► Colab Free T4 SFT ──► Qwen2.5-1.5B Memory Model (GGUF)

ONLINE (Per User Query — Zero Vector DB)
User Query ──► Frozen Executive LLM (Groq) ◄── 3-Stage Natural-Language Interview ──► Local Memory Model (Ollama CPU) ──► Answer
```

### Faithfully Replicated Paper Components
1. **5-Stage Reflection-QA Data Synthesis (`synthesis/`):**
   * **Stage 1 — Dual-Pass Fact Extraction:** Direct explicit facts + Indirect causal/inferred facts per chunk.
   * **Stage 2 — Consolidation:** Deduplicates atomic facts and merges related facts into multi-fact composite QAs.
   * **Stage 3 — Verification & Self-Contained Rewriting:** Verifies faithfulness against source docs and removes dangling pronouns/references.
   * **Stage 4 — Entity Surfacing (`Q_ent`):** Reverse-lookup QA pairs (clues in question → entity name in answer) to defeat the reversal curse.
   * **Stage 5 — Cross-Document Synthesis:** Groups related documents automatically and synthesizes *converging clues* and *parallel properties* across 2–3 docs.
   * *Small-Model Extensions (documented separately):* Paraphrase augmentation (2x per core QA) + ~5% calibrated abstention examples.
2. **Parametric Memory Fine-Tuning (`training/memo_lite_sft.ipynb`):**
   * Runs entirely on a **free Google Colab T4 GPU (16 GB VRAM)** via Unsloth.
   * **4 Research Experiments:**
     1. `full_1.5b`: Main MeMo-Lite (`Qwen2.5-1.5B-Instruct`, 16-bit LoRA `r=64`, assistant-only loss, 8 epochs).
     2. `no_xdoc_1.5b`: Paper Ablation — identical setup trained **without Stage 5 Cross-Document Synthesis**.
     3. `distractors_1.5b`: Noise Robustness — trained with **3 competitor distractor documents** (Corvane Dynamics).
     4. `fullft_0.5b`: Stretch comparison — **Full Fine-Tuning** of `Qwen2.5-0.5B-Instruct` (all weights unfrozen).
3. **3-Stage Multi-Turn Inference Protocol (`inference/executive.py`):**
   * **Stage 1 (Grounding):** Frozen Executive decomposes the query into atomic sub-questions.
   * **Stage 2 (Entity Identification):** Iterative follow-up probing to converge on bridge entities (`e*`).
   * **Stage 3 (Answer Seeking & Synthesis):** Focused factual probes conditioned on `e*`, followed by final synthesis + full interview transcript.
4. **Evaluation Suite (`eval/` & `baselines/`):**
   * Hand-crafted **50-question benchmark** (`data/eval_set.jsonl`): 15 single-hop, 10 reverse entity-surfacing, 15 multi-hop (2–3 hops across docs), 5 comparison/aggregation, and 5 unanswerable hallucination traps.
   * Compared against **Closed-Book** (proves ~0% prior knowledge), **Memory-Alone**, **BM25-RAG**, and **Dense-RAG (MiniLM)** — both clean and under **distractor noise** — scored by an independent LLM judge (`qwen/qwen3.8-27b`).

---

## Project Structure

```text
d:\Memo\
├── corpus/
│   ├── fact_graph.json          # Ground-truth entity-relation graph & multi-hop chains
│   ├── docs/                    # 10 fictional NimbusForge Robotics documents (~6.7k tokens)
│   └── distractors/             # 3 rival Corvane Dynamics docs for noise-robustness testing
├── synthesis/                   # 5-stage Groq Reflection-QA pipeline (cached & resumable)
├── data/                        # Generated JSONL splits + 50-question eval_set.jsonl
├── training/                    # Google Colab Free T4 notebook (Unsloth -> GGUF -> HF Hub)
├── inference/                   # Stateless Ollama Memory Client + 3-Stage Executive Protocol
├── baselines/                   # Closed-Book, BM25-RAG, and Dense-RAG baselines
├── eval/                        # Independent LLM Judge + benchmark runner
└── app/demo.py                  # Side-by-side Streamlit demo (MeMo vs RAG + live transcript)
```

---

## Quickstart

```bash
# 1. Run 5-stage Reflection-QA synthesis (cached & resumable)
.venv\Scripts\python.exe -u -m synthesis.run_all --with-distractors

# 2. Train Memory Models on Google Colab Free T4
#    Upload training/memo_lite_sft.ipynb to colab.research.google.com,
#    add HF_TOKEN in Colab Secrets, choose T4 GPU, and click Runtime -> Run all.

# 3. Run trained Memory Model locally on CPU via Ollama
ollama run hf.co/<HF_USERNAME>/memo-lite-qwen2.5-1.5b-full:Q4_K_M

# 4. Evaluate all systems & launch the side-by-side demo
.venv\Scripts\python.exe -m eval.run_eval --systems closed_book bm25_rag dense_rag memo_full memo_no_xdoc
.venv\Scripts\streamlit.exe run app\demo.py
```

---

## Benchmark Results (12-Question Zero-Leakage Suite)

![MeMo-Lite vs RAG Benchmark Comparison](eval/results/benchmark_comparison.png)

| System | Vector DB? | Single-Hop | Entity Surfacing | **Multi-Hop (2–3 Docs)** | Unanswerable | **Overall** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Closed-Book** *(No Memory)* | No | 0.0% | 0.0% | **0.0%** | 100.0% | **16.7%** |
| **Dense RAG** *(BGE-Small, top-3)* | Yes | 100.0% | 33.3% | **0.0%** | 100.0% | **50.0%** |
| **Dense RAG + Distractors** | Yes | 100.0% | 33.3% | **12.5%** | 100.0% | **54.2%** |
| **BM25 RAG** *(Lexical, top-3)* | Yes | 100.0% | 100.0% | **37.5%** | 100.0% | **79.2%** |
| **0.5B Full-FT Memory** *(1-Shot)* | No | 66.7% | 100.0% | **25.0%** | 100.0% | **66.7%** |
| **1.5B Memory Alone** *(Full, 8 ep)* | No | 50.0% | 66.7% | **50.0%** | 100.0% | **62.5%** |
| **1.5B No-CrossDoc** *(1-Shot)* | No | 100.0% | 100.0% | **50.0%** | 100.0% | **83.3%** |
| **MeMo 3-Stage** *(1.5B No-CrossDoc)* | No | 100.0% | 100.0% | **62.5%** | 100.0% | **87.5%** |
| **1.5B Memory + Distractors** *(MeMo)* | **No** | **100.0%** | **100.0%** | **75.0%** | **100.0%** | **91.7%** |

![Training and Validation Loss Curves](eval/results/training_curves.png)

### Published Hugging Face Artifacts
* **Synthetic Reflection-QA Dataset:** [Muhammadali-254/memo-lite-nimbusforge-qa](https://huggingface.co/datasets/Muhammadali-254/memo-lite-nimbusforge-qa)
* **Trained GGUF Models (`Q4_K_M`):**
  * [memo-lite-qwen2.5-1.5b-distractors](https://huggingface.co/Muhammadali-254/memo-lite-qwen2.5-1.5b-distractors) *(91.7% overall, 75% multi-hop)*
  * [memo-lite-qwen2.5-1.5b-full](https://huggingface.co/Muhammadali-254/memo-lite-qwen2.5-1.5b-full)
  * [memo-lite-qwen2.5-1.5b-no-xdoc](https://huggingface.co/Muhammadali-254/memo-lite-qwen2.5-1.5b-no-xdoc)
  * [memo-lite-qwen2.5-0.5b-fullft](https://huggingface.co/Muhammadali-254/memo-lite-qwen2.5-0.5b-fullft)

---

## Honest Scope, Key Lessons & Next Direction
* **Honest scale note:** At ~6.7k tokens, pasting the entire corpus into a frontier LLM's context window would trivially beat both RAG and MeMo, and single-hop fact lookup favors RAG. The purpose of **MeMo-Lite** is to cleanly reproduce and inspect the **mechanisms** from `arXiv:2605.15156` on $0 compute: parametric knowledge injection in small models, multi-turn Executive ↔ Memory interviewing, the Epoch-3 validation loss inflection point, and distractor regularization.
* **Next practical research direction — Document Syncing:** With RAG, updating a policy doc tomorrow takes seconds of re-embedding. With a parametric Memory Model, knowledge lives inside model weights, so keeping it synchronized with evolving company documents requires either **modular/incremental LoRA adapters** (per quarter or department) or a **hybrid architecture** (Memory Model for deep stable cross-document reasoning + RAG for live daily updates).
