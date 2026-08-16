"""Thin client for Featherless.ai's OpenAI-compatible chat completions API.

All prompts are grounded in a JSON summary produced by signal_processing.py
so the model narrates numbers it was given rather than inventing findings.
"""
from __future__ import annotations

import json
import os

import requests

FEATHERLESS_BASE_URL = "https://api.featherless.ai/v1"
DEFAULT_MODEL = "featherless-ai/Qwerky-72B"

SYSTEM_PROMPT = (
    "You are a neuro-signal research assistant. You are given a JSON summary of "
    "band-power features and anomaly scores computed by a deterministic signal-"
    "processing pipeline over an EEG recording. Ground every statement strictly "
    "in the provided JSON. Never invent timestamps, channels, or values that are "
    "not present in the data. If asked something the data cannot answer, say so "
    "explicitly. This is a research/educational tool, not a diagnostic device — "
    "make that limitation clear in your first response."
)


class FeatherlessClient:
    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL):
        self.api_key = api_key or os.environ.get("FEATHERLESS_API_KEY", "")
        self.model = model

    def _chat(self, messages: list[dict], max_tokens: int = 700) -> str:
        if not self.api_key:
            raise RuntimeError(
                "No Featherless API key set. Export FEATHERLESS_API_KEY or "
                "enter it in the sidebar."
            )
        resp = requests.post(
            f"{FEATHERLESS_BASE_URL}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": 0.3,
            },
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    def generate_report(self, summary_json: dict) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Here is the computed feature summary for this recording:\n\n"
                    f"{json.dumps(summary_json, indent=2)}\n\n"
                    "Write a short clinical-research-style interpretation: "
                    "(1) overall recording summary, (2) each flagged anomalous "
                    "window with channel, time range, and likely dominant band, "
                    "(3) a plain-language caveat that this is heuristic anomaly "
                    "detection, not a diagnosis."
                ),
            },
        ]
        return self._chat(messages)

    def answer_question(self, summary_json: dict, history: list[dict], question: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Computed feature summary for this recording:\n\n"
                    f"{json.dumps(summary_json, indent=2)}"
                ),
            },
            {"role": "assistant", "content": "Understood, I'll answer using only this data."},
            *history,
            {"role": "user", "content": question},
        ]
        return self._chat(messages)
