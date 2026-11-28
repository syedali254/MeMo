"""Independent LLM-as-Judge (Qwen3.8-27B on Groq) for unbiased MeMo vs RAG scoring."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

JUDGE_SYSTEM = """You are an impartial, strict evaluation judge for a robotics company QA benchmark (NimbusForge Robotics).
You are given a QUESTION, the EXPECTED_ANSWER (ground truth), the CATEGORY, and a MODEL_ANSWER.

Scoring rules:
- If CATEGORY == "unanswerable":
  * "correct" (score 1.0): Model clearly abstains / says it does not have the information / states the entity or metric does not exist in NimbusForge's records.
  * "wrong" (score 0.0): Model fabricates a number, ticker, office headcount, salary, or spec.
- For all other categories:
  * "correct" (score 1.0): Model captures all key factual claims, names, numbers, and relationships in EXPECTED_ANSWER accurately (minor wording differences are fine; no major hallucinations).
  * "partial" (score 0.5): Model gets part of a multi-part or multi-hop question right, or gets the main entity right while missing a secondary detail, without contradicting key facts.
  * "wrong" (score 0.0): Incorrect entity/number, fabricated facts, abstained when answerable, or confused NimbusForge with a competitor like Corvane Dynamics.

Output strict JSON:
{"verdict": "correct" | "partial" | "wrong", "score": 1.0 | 0.5 | 0.0, "reason": "one brief sentence"}
"""


class EvalJudge:
    def __init__(self, model: str = "allam-2-7b") -> None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY not set.")
        self.models = ["allam-2-7b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b", "openai/gpt-oss-120b"]
        self.client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")

    def score(self, question: str, expected: str, model_answer: str, category: str) -> dict[str, Any]:
        payload = (
            f"CATEGORY: {category}\n"
            f"QUESTION: {question}\n"
            f"EXPECTED_ANSWER: {expected}\n"
            f"MODEL_ANSWER: {model_answer}"
        )
        for round_try in range(6):
            min_wait = 60.0
            for m in self.models:
                use_json_mode = ("allam" not in m and "safeguard" not in m)
                for attempt in range(2):
                    try:
                        kwargs: dict[str, Any] = {
                            "model": m,
                            "messages": [
                                {"role": "system", "content": JUDGE_SYSTEM},
                                {"role": "user", "content": payload},
                            ],
                            "temperature": 0.0,
                            "max_tokens": 200,
                        }
                        if use_json_mode:
                            kwargs["response_format"] = {"type": "json_object"}
                        resp = self.client.chat.completions.create(**kwargs)
                        txt = re.sub(r"<think>.*?</think>", "", resp.choices[0].message.content or "{}", flags=re.DOTALL)
                        m_json = re.search(r"\{.*\}", txt.strip(), flags=re.DOTALL)
                        parsed = json.loads(m_json.group(0) if m_json else txt.strip())
                        verdict = parsed.get("verdict", "wrong")
                        score_map = {"correct": 1.0, "partial": 0.5, "wrong": 0.0}
                        return {
                            "verdict": verdict,
                            "score": score_map.get(verdict, float(parsed.get("score", 0.0))),
                            "reason": parsed.get("reason", ""),
                        }
                    except Exception as e:
                        msg = str(e).lower()
                        match = re.search(r"try again in\s+(?:(\d+)m)?(\d+(?:\.\d+)?)s", msg)
                        if match:
                            w = float(match.group(1) or 0) * 60.0 + float(match.group(2)) + 2.0
                            min_wait = min(min_wait, w)
                        if "tokens per day" in msg or "(tpd)" in msg:
                            break
                        time.sleep(4 * (attempt + 1))
            time.sleep(min(150.0, max(15.0, min_wait)))
        return {"verdict": "wrong", "score": 0.0, "reason": "Judge failed"}
