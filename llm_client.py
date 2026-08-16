"""Thin client for OpenAI-compatible chat completions APIs.

Supports multiple providers behind one interface (Featherless.ai, OpenRouter,
Groq, ...) so the app isn't blocked by any single provider's signup friction.
All prompts are grounded in a JSON summary produced by signal_processing.py
so the model narrates numbers it was given rather than inventing findings.
"""
from __future__ import annotations

import json
import os

import requests

# Each provider exposes an OpenAI-compatible /chat/completions endpoint.
# OpenRouter is the default: card-free signup (Google/GitHub OAuth) and it
# hosts several no-cost ":free" models, which matters when a provider's
# "free" credits still gate signup behind a card (as Featherless did for us).
PROVIDERS = {
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "meta-llama/llama-3.3-70b-instruct:free",
        "env_var": "OPENROUTER_API_KEY",
        "signup_url": "https://openrouter.ai/keys",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.3-70b-versatile",
        "env_var": "GROQ_API_KEY",
        "signup_url": "https://console.groq.com/keys",
    },
    "featherless": {
        "base_url": "https://api.featherless.ai/v1",
        "default_model": "featherless-ai/Qwerky-72B",
        "env_var": "FEATHERLESS_API_KEY",
        "signup_url": "https://featherless.ai",
    },
}
DEFAULT_PROVIDER = "openrouter"
DEFAULT_MODEL = PROVIDERS[DEFAULT_PROVIDER]["default_model"]

SYSTEM_PROMPT = (
    "You are a neuro-signal research assistant. You are given a JSON summary of "
    "band-power features and anomaly scores computed by a deterministic signal-"
    "processing pipeline over an EEG recording. Ground every statement strictly "
    "in the provided JSON. Never invent timestamps, channels, or values that are "
    "not present in the data. If asked something the data cannot answer, say so "
    "explicitly. This is a research/educational tool, not a diagnostic device — "
    "make that limitation clear in your first response."
)


class LLMClient:
    def __init__(
        self,
        provider: str = DEFAULT_PROVIDER,
        api_key: str | None = None,
        model: str | None = None,
    ):
        if provider not in PROVIDERS:
            raise ValueError(f"Unknown provider '{provider}'. Choose from {list(PROVIDERS)}")
        self.provider = provider
        cfg = PROVIDERS[provider]
        self.base_url = cfg["base_url"]
        self.api_key = api_key or os.environ.get(cfg["env_var"], "")
        self.model = model or cfg["default_model"]

    def _chat(self, messages: list[dict], max_tokens: int = 700) -> str:
        if not self.api_key:
            cfg = PROVIDERS[self.provider]
            raise RuntimeError(
                f"No API key set for {self.provider}. Get a free key at "
                f"{cfg['signup_url']}, then export {cfg['env_var']} or paste it "
                "into the sidebar."
            )
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self.provider == "openrouter":
            # optional but recommended by OpenRouter for routing/analytics
            headers["HTTP-Referer"] = "https://github.com/PhantomTee/neurosignal"
            headers["X-Title"] = "NeuroSignal"
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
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


# Backward-compatible alias
FeatherlessClient = LLMClient
