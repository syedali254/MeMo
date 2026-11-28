"""Resilient, cached, round-robin Groq API client with per-model TPM/TPD cooldowns."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import APIError, OpenAI, RateLimitError

load_dotenv()

DEFAULT_MODEL_POOL = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]


def _strip_thinking_and_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _parse_json_loose(text: str) -> dict[str, Any]:
    cleaned = _strip_thinking_and_fences(text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


class GroqSynthesisClient:
    """OpenAI-compatible Groq client with disk cache, round-robin rotation & smart cooldowns."""

    def __init__(
        self,
        model_pool: list[str] | None = None,
        cache_path: str | Path = "data/.groq_cache.jsonl",
        min_delay_seconds: float = 0.8,
    ) -> None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY not found in environment or .env file.")
        self.client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1", timeout=60.0)
        self.model_pool = list(model_pool or DEFAULT_MODEL_POOL)
        self.exhausted_models: set[str] = set()
        self.cooldown_until: dict[str, float] = {m: 0.0 for m in self.model_pool}
        self._rr_idx = 0
        self.min_delay_seconds = min_delay_seconds
        self._last_call_ts = 0.0

        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, dict[str, Any]] = {}
        self._load_cache()

        self.stats = {
            "cache_hits": 0,
            "api_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "by_model": {},
        }

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        with self.cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    self._cache[row["key"]] = row["response"]
                except Exception:
                    continue

    def _save_cache_entry(self, key: str, response: dict[str, Any], model: str) -> None:
        self._cache[key] = response
        with self.cache_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "model": model, "response": response}, ensure_ascii=False) + "\n")

    @staticmethod
    def _make_key(tag: str, system_prompt: str, user_prompt: str) -> str:
        payload = f"{tag}\n---\n{system_prompt}\n---\n{user_prompt}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _active_models(self) -> list[str]:
        return [m for m in self.model_pool if m not in self.exhausted_models]

    def _pick_ready_model(self) -> str:
        active = self._active_models()
        if not active:
            raise RuntimeError(
                "All Groq models in the pool hit their daily rate limit (TPD/RPD). "
                "Progress is safely cached in data/.groq_cache.jsonl — re-run tomorrow to resume seamlessly."
            )
        now = time.time()
        # Try round-robin order for any model not currently cooling down
        for offset in range(len(active)):
            m = active[(self._rr_idx + offset) % len(active)]
            if self.cooldown_until.get(m, 0.0) <= now:
                self._rr_idx = (self._rr_idx + offset + 1) % len(active)
                return m
        # All active models are cooling down: sleep only until the earliest one wakes up
        earliest = min(active, key=lambda m: self.cooldown_until.get(m, 0.0))
        sleep_s = max(0.5, self.cooldown_until[earliest] - now)
        print(f"[Groq] All models cooling down — waiting {sleep_s:.1f}s for {earliest}...", flush=True)
        time.sleep(sleep_s)
        return earliest

    def call_json(
        self,
        tag: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 3000,
        preferred_model: str | None = None,
    ) -> dict[str, Any]:
        key = self._make_key(tag, system_prompt, user_prompt)
        if key in self._cache:
            self.stats["cache_hits"] += 1
            return self._cache[key]

        last_err: Exception | None = None
        use_json_mode = True
        for attempt in range(20):
            model = self._pick_ready_model()
            elapsed = time.time() - self._last_call_ts
            if elapsed < self.min_delay_seconds:
                time.sleep(self.min_delay_seconds - elapsed)

            try:
                self._last_call_ts = time.time()
                call_max_tokens = min(max_tokens, 920) if "qwen" in model else max_tokens
                kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": temperature,
                    "max_tokens": call_max_tokens,
                }
                if use_json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                resp = self.client.chat.completions.create(**kwargs)
                content = resp.choices[0].message.content or "{}"
                parsed = _parse_json_loose(content)

                usage = resp.usage
                if usage:
                    self.stats["prompt_tokens"] += usage.prompt_tokens or 0
                    self.stats["completion_tokens"] += usage.completion_tokens or 0
                    self.stats["total_tokens"] += usage.total_tokens or 0
                    self.stats["by_model"][model] = (
                        self.stats["by_model"].get(model, 0) + (usage.total_tokens or 0)
                    )
                self.stats["api_calls"] += 1
                self._save_cache_entry(key, parsed, model)
                return parsed

            except RateLimitError as e:
                last_err = e
                msg = str(e).lower()
                is_daily = (
                    "tokens per day" in msg
                    or "requests per day" in msg
                    or "(tpd)" in msg
                    or "(rpd)" in msg
                )
                wait_s = 15.0
                match = re.search(r"try again in\s+(?:(\d+)h)?(?:(\d+)m)?(\d+(?:\.\d+)?)s", msg)
                if match:
                    hrs = float(match.group(1) or 0)
                    mins = float(match.group(2) or 0)
                    secs = float(match.group(3))
                    wait_s = hrs * 3600.0 + mins * 60.0 + secs + 1.5
                if wait_s > 1800.0:
                    print(f"[Groq] {model} hit long daily limit (wait={wait_s:.0f}s); removing from active pool.", flush=True)
                    self.exhausted_models.add(model)
                    continue
                if is_daily:
                    print(f"[Groq] {model} sliding TPD bucket -> cooling {wait_s:.0f}s", flush=True)
                    self.cooldown_until[model] = time.time() + wait_s
                    continue
                wait_s = min(90.0, wait_s)
                if "request too large" in msg:
                    max_tokens = max(1100, min(max_tokens - 600, 1400))
                print(f"[Groq] {model} 429 -> cooling {wait_s:.1f}s (max_tok={max_tokens}) | {str(e)[:110]}", flush=True)
                self.cooldown_until[model] = time.time() + wait_s

            except (APIError, json.JSONDecodeError, ValueError) as e:
                last_err = e
                err_str = str(e)
                if "failed to validate json" in err_str.lower() or "json_validate_failed" in err_str.lower():
                    use_json_mode = False
                print(
                    f"[Groq] Error on {model} [{tag}] (attempt {attempt + 1}): {err_str[:120]}",
                    flush=True,
                )
                self.cooldown_until[model] = time.time() + 4.0

        raise RuntimeError(f"Failed Groq JSON call [{tag}]: {last_err}")

    def print_stats(self, label: str = "Synthesis") -> None:
        print(
            f"[{label}] API calls: {self.stats['api_calls']} | "
            f"Cache hits: {self.stats['cache_hits']} | "
            f"Tokens: {self.stats['total_tokens']:,} "
            f"(in={self.stats['prompt_tokens']:,}, out={self.stats['completion_tokens']:,})",
            flush=True,
        )
        if self.stats["by_model"]:
            for m, toks in self.stats["by_model"].items():
                print(f"    - {m}: {toks:,} tokens", flush=True)
