"""MeMo 3-Stage Executive Inference Protocol (Grounding -> Entity ID -> Answer Synthesis)."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from inference.memory_client import OllamaMemoryClient

load_dotenv()

STAGE1_PROMPT = """You are the frozen Executive Model in MeMo (Memory as a Model), executing STAGE 1: GROUNDING.
You do NOT have raw documents — you query a stateless parametric Memory Model trained on NimbusForge Robotics (including cross-document links).

CRITICAL RULES FOR STATELESS MEMORY QUERIES:
1. Every sub-question goes to the Memory Model IN ISOLATION with NO chat history.
2. NEVER use unresolved references like "that person", "that VP", "that project", "that robot", "that supplier", or "they"!
3. In Stage 1, ONLY ask:
   - First-hop questions whose entities ARE ALREADY EXPLICITLY NAMED in the user's prompt (e.g., "Who was the Incident Commander of the March 2026 Silent Drift Outage (INC-2026-0314) at NimbusForge Robotics?"), AND/OR
   - One self-contained cross-document question if the user's question is multi-hop.
4. Do NOT ask about downstream hops whose entity name you don't know yet — you will ask those in Stage 2 & Stage 3 once you learn the exact entity name!
5. Ask 1 to 3 open factual questions (NEVER Yes/No questions).

Output strict JSON: {"sub_questions": ["..."], "reasoning": "brief note"}
"""

STAGE2_PROMPT = """You are the frozen Executive Model in MeMo (Memory as a Model), executing STAGE 2: ENTITY IDENTIFICATION & NEXT-HOP PROBING.
Review the user's question and the Stage 1 Memory responses below.

CRITICAL RULES:
1. Look at the concrete entity names discovered in Stage 1 (e.g. a person's name, robot model, project codename, customer, or supplier).
2. If the user's question requires a next hop about a newly discovered entity (e.g., who Maren Lindqvist reports to, or what simulator Tomasz Kowalski owns, or when Priya Nair joined), write 1 or 2 OPEN factual questions ("Who/What/When/Which/How much...") that EXPLICITLY PLUG IN THAT EXACT ENTITY NAME, and set "done": false.
3. NEVER use "that person/VP/project" and NEVER ask Yes/No confirmation questions (small Memory Models agree sycophantically to Yes/No questions!).
4. If all bridge entities AND all facts needed to answer the user's question are already present (or if the Memory Model states the topic is not in its memory), set "done": true.

Output strict JSON:
{
  "done": true/false,
  "identified_entities": ["..."],
  "follow_up_questions": ["..."],
  "reasoning": "brief note"
}
"""

STAGE3_PROBE_PROMPT = """You are the frozen Executive Model in MeMo (Memory as a Model), executing STAGE 3: FINAL FACT VERIFICATION.
Review the user's question and the interview transcript so far.

Rules:
- Check if any final detail (e.g. a 3rd-hop acquisition price, a policy threshold, a date, or a weekly review time) for an already-identified entity is still missing.
- If missing, ask 1 or 2 short OPEN questions ("What/When/Which/How much...") explicitly naming the entity, and set "ready_to_synthesize": false.
- NEVER ask Yes/No questions and NEVER use vague pronouns.
- If you already have all facts needed (or the Memory Model clearly lacks information on an unanswerable topic), set "ready_to_synthesize": true.

Output strict JSON:
{
  "ready_to_synthesize": true/false,
  "probe_questions": ["..."],
  "reasoning": "brief note"
}
"""

STAGE3_SYNTHESIS_PROMPT = """You are the frozen Executive Model in MeMo (Memory as a Model), executing FINAL ANSWER SYNTHESIS.
Answer the user's original question using ONLY the facts gathered from the Memory Model in the interview transcript below.

Strict Rules:
- Be concise, precise, and direct (2-4 sentences). Include all specific numbers, names, dates, and relationships requested.
- If two memory turns conflict slightly, prefer answers to specific, entity-named questions over broad multi-part questions.
- If the Memory Model indicated it does not have information about the topic (e.g., Q4 2026 revenue, London office, salaries, stock ticker, non-existent robots), DO NOT GUESS — state clearly that the information is not in NimbusForge Robotics' memory.
- Output strict JSON:
{
  "final_answer": "...",
  "abstained": true/false,
  "key_facts_used": ["...", "..."]
}
"""


def _parse_json(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"<think>.*?</think>", "", text.strip(), flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise


class MeMoExecutive:
    """Frozen Executive Model (via Groq) orchestrating the 3-stage MeMo protocol."""

    def __init__(
        self,
        memory_client: OllamaMemoryClient,
        executive_model: str = "openai/gpt-oss-120b",
        stage2_max_rounds: int = 1,
        stage3_max_rounds: int = 1,
    ) -> None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY not set.")
        self.groq = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
        self.memory = memory_client
        self.executive_model = executive_model
        self.stage2_max_rounds = stage2_max_rounds
        self.stage3_max_rounds = stage3_max_rounds

    def _exec_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        pool = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "allam-2-7b"]
        last_err: Exception | None = None
        for round_try in range(6):
            min_wait = 60.0
            for m in pool:
                use_json_mode = ("safeguard" not in m and "allam" not in m)
                max_tok = 650 if "qwen" in m else 900
                for attempt in range(2):
                    try:
                        kwargs: dict[str, Any] = {
                            "model": m,
                            "messages": [
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_prompt},
                            ],
                            "temperature": 0.0,
                            "max_tokens": max_tok,
                        }
                        if use_json_mode:
                            kwargs["response_format"] = {"type": "json_object"}
                        resp = self.groq.chat.completions.create(**kwargs)
                        return _parse_json(resp.choices[0].message.content or "{}")
                    except Exception as e:
                        last_err = e
                        msg = str(e).lower()
                        match = re.search(r"try again in\s+(?:(\d+)m)?(\d+(?:\.\d+)?)s", msg)
                        if match:
                            w = float(match.group(1) or 0) * 60.0 + float(match.group(2)) + 2.0
                            min_wait = min(min_wait, w)
                        if "tokens per day" in msg or "(tpd)" in msg:
                            break
                        if "failed to validate json" in msg or "failed to generate json" in msg:
                            use_json_mode = False
                        time.sleep(3 * (attempt + 1))
            time.sleep(min(120.0, max(15.0, min_wait)))
        raise RuntimeError(f"Executive Groq call failed across pool: {last_err}")

    @staticmethod
    def _format_transcript(transcript: list[dict[str, Any]]) -> str:
        lines = []
        for idx, turn in enumerate(transcript, 1):
            lines.append(f"[{idx} | {turn['stage']}] Q: {turn['question']}\n    Memory: {turn['answer']}")
        return "\n".join(lines)

    def answer(self, user_question: str) -> dict[str, Any]:
        t0 = time.time()
        transcript: list[dict[str, Any]] = []
        stage_notes: list[dict[str, Any]] = []
        asked_lower: set[str] = set()

        def query_memory(stage_label: str, questions: list[str]) -> list[dict[str, Any]]:
            fresh = [q.strip() for q in questions if q.strip() and q.strip().lower() not in asked_lower]
            for q in fresh:
                asked_lower.add(q.lower())
            if not fresh:
                return []
            replies = self.memory.ask_batch(fresh)
            for r in replies:
                transcript.append({"stage": stage_label, **r})
            return replies

        # === STAGE 1: GROUNDING ===
        s1 = self._exec_json(STAGE1_PROMPT, f"USER QUESTION:\n{user_question}")
        raw_subs = s1.get("sub_questions", [])
        sub_qs = [user_question] + [q for q in raw_subs if q.strip().lower() != user_question.strip().lower()][:2]
        stage_notes.append({"stage": "Stage 1: Grounding", "reasoning": s1.get("reasoning", "")})
        query_memory("Stage 1: Grounding", sub_qs)

        # === STAGE 2: ENTITY IDENTIFICATION & NEXT-HOP PROBING ===
        identified_entities: list[str] = []
        for r_idx in range(1, self.stage2_max_rounds + 1):
            prompt = (
                f"USER QUESTION:\n{user_question}\n\n"
                f"INTERVIEW TRANSCRIPT SO FAR:\n{self._format_transcript(transcript)}\n\n"
                f"Stage 2 Round {r_idx} of {self.stage2_max_rounds}."
            )
            s2 = self._exec_json(STAGE2_PROMPT, prompt)
            identified_entities = s2.get("identified_entities", identified_entities)
            stage_notes.append(
                {
                    "stage": f"Stage 2: Entity ID (Round {r_idx})",
                    "done": s2.get("done", False),
                    "identified_entities": identified_entities,
                    "reasoning": s2.get("reasoning", ""),
                }
            )
            if s2.get("done", False):
                break
            follow_ups = s2.get("follow_up_questions", [])[:2]
            if not query_memory(f"Stage 2: Entity ID (R{r_idx})", follow_ups):
                break

        # === STAGE 3: FINAL VERIFICATION + SYNTHESIS ===
        for r_idx in range(1, self.stage3_max_rounds + 1):
            prompt = (
                f"USER QUESTION:\n{user_question}\n\n"
                f"IDENTIFIED ENTITIES: {identified_entities}\n\n"
                f"INTERVIEW TRANSCRIPT SO FAR:\n{self._format_transcript(transcript)}\n\n"
                f"Stage 3 Probe Round {r_idx} of {self.stage3_max_rounds}."
            )
            s3p = self._exec_json(STAGE3_PROBE_PROMPT, prompt)
            stage_notes.append(
                {
                    "stage": f"Stage 3: Answer Seeking (Round {r_idx})",
                    "ready": s3p.get("ready_to_synthesize", False),
                    "reasoning": s3p.get("reasoning", ""),
                }
            )
            if s3p.get("ready_to_synthesize", False):
                break
            probes = s3p.get("probe_questions", [])[:2]
            if not query_memory(f"Stage 3: Answer Seeking (R{r_idx})", probes):
                break

        synth_prompt = (
            f"USER QUESTION:\n{user_question}\n\n"
            f"IDENTIFIED ENTITIES: {identified_entities}\n\n"
            f"COMPLETE MEMORY INTERVIEW TRANSCRIPT:\n{self._format_transcript(transcript)}"
        )
        final = self._exec_json(STAGE3_SYNTHESIS_PROMPT, synth_prompt)

        return {
            "question": user_question,
            "final_answer": final.get("final_answer", ""),
            "abstained": bool(final.get("abstained", False)),
            "key_facts_used": final.get("key_facts_used", []),
            "identified_entities": identified_entities,
            "memory_calls": len(transcript),
            "transcript": transcript,
            "stage_notes": stage_notes,
            "total_latency_s": round(time.time() - t0, 2),
        }
