"""Generate the ready-to-run Google Colab Free T4 notebook for MeMo-Lite fine-tuning."""

from __future__ import annotations

import json
from pathlib import Path


def md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


CELL4_CODE = """
# 4. Define Experiment Configs & Training Helper (Transformers v5 + Unsloth 2026 compatible)
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template, train_on_responses_only

import gc
import inspect
import json
import time
import torch
from pathlib import Path
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

EXPERIMENT_SPECS = {
    "full_1.5b": {
        "base_model": "unsloth/Qwen2.5-1.5B-Instruct",
        "train_file": "reflection_qa_train.jsonl",
        "val_file": "reflection_qa_val.jsonl",
        "hf_repo": f"{HF_USERNAME}/memo-lite-qwen2.5-1.5b-full",
        "mode": "lora",
        "lora_r": 64,
        "epochs": 8,
        "lr": 1.5e-4,
        "batch_size": 4,
        "grad_accum": 4,
    },
    "no_xdoc_1.5b": {
        "base_model": "unsloth/Qwen2.5-1.5B-Instruct",
        "train_file": "reflection_qa_no_xdoc_train.jsonl",
        "val_file": "reflection_qa_no_xdoc_val.jsonl",
        "hf_repo": f"{HF_USERNAME}/memo-lite-qwen2.5-1.5b-no-xdoc",
        "mode": "lora",
        "lora_r": 64,
        "epochs": 8,
        "lr": 1.5e-4,
        "batch_size": 4,
        "grad_accum": 4,
    },
    "distractors_1.5b": {
        "base_model": "unsloth/Qwen2.5-1.5B-Instruct",
        "train_file": "reflection_qa_with_distractors_train.jsonl",
        "val_file": "reflection_qa_with_distractors_val.jsonl",
        "hf_repo": f"{HF_USERNAME}/memo-lite-qwen2.5-1.5b-distractors",
        "mode": "lora",
        "lora_r": 64,
        "epochs": 8,
        "lr": 1.5e-4,
        "batch_size": 4,
        "grad_accum": 4,
    },
    "fullft_0.5b": {
        "base_model": "unsloth/Qwen2.5-0.5B-Instruct",
        "train_file": "reflection_qa_train.jsonl",
        "val_file": "reflection_qa_val.jsonl",
        "hf_repo": f"{HF_USERNAME}/memo-lite-qwen2.5-0.5b-fullft",
        "mode": "full_ft",
        "epochs": 6,
        "lr": 5e-5,
        "batch_size": 4,
        "grad_accum": 4,
    },
}

MEMORY_SYSTEM_PROMPT = (
    "You are the dedicated parametric Memory Model for NimbusForge Robotics. "
    "Answer questions directly, accurately, and concisely from your internalized memory. "
    "If a fact is not in your memory, clearly state that you do not have information about it."
)

SANITY_QUESTIONS = [
    "In what year and city was NimbusForge Robotics founded, and who were its two co-founders?",
    "Which NimbusForge engineer owns ForgeSim, authored the Helios-Nav v4.8.3 patch, and leads Project Meridian?",
    "The Incident Commander of INC-2026-0314 reports to which VP, and through which acquisition did that VP join NimbusForge?",
    "What was NimbusForge Robotics' Q4 2026 quarterly revenue?",
]


def run_experiment(exp_name: str):
    spec = EXPERIMENT_SPECS[exp_name]
    if spec["train_file"] not in LOCAL_DATA:
        print(f"Skipping {exp_name}: {spec['train_file']} not available.")
        return

    gc.collect()
    torch.cuda.empty_cache()

    print("\\n" + "=" * 72)
    print(f"STARTING EXPERIMENT: {exp_name} ({spec['base_model']} | mode={spec['mode']})")
    print("=" * 72)
    t0 = time.time()

    is_full_ft = spec["mode"] == "full_ft"
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=spec["base_model"],
        max_seq_length=1024,
        dtype=torch.float32 if is_full_ft else torch.float16,
        load_in_4bit=False,
        full_finetuning=is_full_ft,
    )
    tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")

    if spec["mode"] == "lora":
        model = FastLanguageModel.get_peft_model(
            model,
            r=spec["lora_r"],
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            lora_alpha=spec["lora_r"],
            lora_dropout=0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=3407,
        )

    def format_chat(examples):
        texts = [
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            for msgs in examples["messages"]
        ]
        return {"text": texts}

    train_ds = load_dataset("json", data_files=LOCAL_DATA[spec["train_file"]], split="train").map(
        format_chat, batched=True
    )
    val_ds = load_dataset("json", data_files=LOCAL_DATA[spec["val_file"]], split="train").map(
        format_chat, batched=True
    )

    out_dir = f"outputs/{exp_name}"
    cfg_params = inspect.signature(SFTConfig.__init__).parameters
    cfg_kwargs = dict(
        per_device_train_batch_size=spec["batch_size"],
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=spec["grad_accum"],
        num_train_epochs=spec["epochs"],
        learning_rate=spec["lr"],
        warmup_steps=25,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        weight_decay=0.01,
        fp16=not is_full_ft,
        bf16=False,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="none",
        seed=3407,
        output_dir=out_dir,
        dataset_text_field="text",
        packing=False,
    )
    if "max_length" in cfg_params:
        cfg_kwargs["max_length"] = 1024
    elif "max_seq_length" in cfg_params:
        cfg_kwargs["max_seq_length"] = 1024

    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs = dict(
        model=model,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=SFTConfig(**cfg_kwargs),
    )
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)

    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\\n",
        response_part="<|im_start|>assistant\\n",
    )

    train_result = trainer.train()
    elapsed_min = (time.time() - t0) / 60.0
    print(f"[{exp_name}] Training finished in {elapsed_min:.1f} min | train_loss={train_result.training_loss:.4f}")

    metrics_path = Path(out_dir) / "training_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_payload = {
        "experiment": exp_name,
        "spec": spec,
        "elapsed_minutes": round(elapsed_min, 2),
        "final_train_loss": round(float(train_result.training_loss), 4),
        "log_history": trainer.state.log_history,
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print(f"\\n--- Sanity Quiz: {exp_name} ---")
    FastLanguageModel.for_inference(model)
    sanity_outputs = []
    for q in SANITY_QUESTIONS:
        msgs = [
            {"role": "system", "content": MEMORY_SYSTEM_PROMPT},
            {"role": "user", "content": q},
        ]
        prompt_text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        model_inputs = tokenizer([prompt_text], return_tensors="pt").to("cuda")
        out_ids = model.generate(
            **model_inputs, max_new_tokens=128, do_sample=False
        )
        ans = tokenizer.decode(
            out_ids[0][model_inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()
        print(f"Q: {q}\\nA: {ans}\\n")
        sanity_outputs.append({"question": q, "answer": ans})

    metrics_payload["sanity_quiz"] = sanity_outputs
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    repo_id = spec["hf_repo"]
    print(f"[{exp_name}] Exporting Q4_K_M GGUF and pushing to https://huggingface.co/{repo_id} ...")
    model.push_to_hub_gguf(
        repo_id,
        tokenizer,
        quantization_method="q4_k_m",
        token=HF_TOKEN,
    )
    hf_api.upload_file(
        path_or_fileobj=str(metrics_path),
        path_in_repo="training_metrics.json",
        repo_id=repo_id,
        repo_type="model",
    )
    print(f"[{exp_name}] DONE! Available via: ollama run hf.co/{repo_id}:Q4_K_M")

    del trainer, model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

print("Training helper ready!")
"""

cells = [
    md_cell(
        """
# MeMo-Lite: Memory Model Fine-Tuning on Google Colab (Free T4 GPU)

This notebook trains the compact **Parametric Memory Models** for our lightweight replication of **MeMo: Memory as a Model** (`arXiv:2605.15156`) on the fictional **NimbusForge Robotics** corpus.

### Before clicking `Runtime -> Run all`:
1. Go to **Runtime -> Change runtime type -> T4 GPU** (Free tier).
2. Click the **key icon (Secrets)** in the left sidebar of Colab.
3. Add a secret named `HF_TOKEN` with your Hugging Face Write token, and toggle **Notebook access ON**.
4. Click **Runtime -> Run all** and keep this tab open (~30–45 min for all runs).
        """
    ),
    code_cell(
        """
# 1. Verify Free T4 GPU & Configure Runs
import torch
!nvidia-smi

assert torch.cuda.is_available(), "No GPU detected! Switch Runtime -> Change runtime type -> T4 GPU."
print("CUDA device:", torch.cuda.get_device_name(0))

HF_USERNAME = "Muhammadali-254"
DATASET_REPO = f"{HF_USERNAME}/memo-lite-nimbusforge-qa"

EXPERIMENTS_TO_RUN = [
    "full_1.5b",
    "no_xdoc_1.5b",
    "distractors_1.5b",
    "fullft_0.5b",
]
print("Planned experiments:", EXPERIMENTS_TO_RUN)
        """
    ),
    code_cell(
        """
# 2. Install Unsloth & Training Dependencies (~1-2 minutes on Colab)
!pip install -q --upgrade unsloth trl peft accelerate bitsandbytes "datasets>=3.4.1" huggingface_hub hf_transfer
print("Dependencies installed successfully!")
        """
    ),
    code_cell(
        """
# 3. Authenticate with Hugging Face & Download Reflection-QA Datasets
import os
from google.colab import userdata
from huggingface_hub import HfApi, hf_hub_download, login

try:
    HF_TOKEN = userdata.get("HF_TOKEN")
except Exception:
    HF_TOKEN = os.environ.get("HF_TOKEN")

assert HF_TOKEN, "HF_TOKEN not found! Add HF_TOKEN in Colab Secrets (key icon on left sidebar) and enable Notebook access."
login(token=HF_TOKEN)
hf_api = HfApi(token=HF_TOKEN)
print("Logged into Hugging Face as:", hf_api.whoami()["name"])

DATASET_FILES = [
    "reflection_qa_train.jsonl",
    "reflection_qa_val.jsonl",
    "reflection_qa_no_xdoc_train.jsonl",
    "reflection_qa_no_xdoc_val.jsonl",
    "reflection_qa_with_distractors_train.jsonl",
    "reflection_qa_with_distractors_val.jsonl",
]

LOCAL_DATA = {}
for fname in DATASET_FILES:
    try:
        LOCAL_DATA[fname] = hf_hub_download(
            repo_id=DATASET_REPO, filename=fname, repo_type="dataset", token=HF_TOKEN
        )
        n_lines = sum(1 for _ in open(LOCAL_DATA[fname], encoding="utf-8"))
        print(f"Downloaded {fname}: {n_lines} examples")
    except Exception as e:
        print(f"Optional file {fname} not found yet: {e}")
        """
    ),
    code_cell(CELL4_CODE),
    code_cell(
        """
# 5. Run All Selected Experiments Sequentially!
for exp in EXPERIMENTS_TO_RUN:
    run_experiment(exp)

print("\\nALL DONE! All trained Memory Models are uploaded to Hugging Face Hub.")
        """
    ),
]

notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}

out_path = Path("training/memo_lite_sft.ipynb")
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
print(f"Wrote updated Colab notebook -> {out_path.resolve()} ({len(cells)} cells)")
