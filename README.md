# NeuroSignal

Grounded AI interpretation of EEG data, built for the **Impact Forge: Summer 2026 Hackathon** (Computational Research track).

A deterministic signal-processing pipeline extracts band-power features from multi-channel EEG and flags statistically anomalous windows. An LLM then narrates those results in plain language and answers follow-up questions — but it only ever sees the structured JSON the pipeline computed, so it can't hallucinate findings the data doesn't support.

The LLM layer is provider-agnostic (`llm_client.py`) and works against any OpenAI-compatible chat completions endpoint. It defaults to **[OpenRouter](https://openrouter.ai/keys)** (card-free signup via Google/GitHub OAuth, free `:free`-tier models) since Featherless.ai's own signup flow required a card despite advertising free hackathon credits; Featherless and Groq are also supported as drop-in alternatives by switching the provider in the sidebar.

> **Not a diagnostic device.** This is a research/educational demo of a grounded-LLM interpretation pattern applied to biosignal data, not a clinical tool.

## Why

Most "AI + health data" demos are a chatbot with a system prompt. That's not a computational research contribution — it's a wrapper. NeuroSignal instead does the actual signal processing itself (Welch's method PSD, band-power integration, robust MAD-based anomaly scoring) and constrains the LLM to *only* explain numbers that pipeline produced. The interesting problem is grounding, not prompting.

## Architecture

```mermaid
flowchart LR
    A[EEG source] -->|synthetic generator or CSV upload| B[signal_processing.py]
    B -->|windowed Welch PSD per channel| C[Band power per band<br/>delta/theta/alpha/beta/gamma]
    C --> D[Robust z-score anomaly scoring<br/>median/MAD baseline per channel]
    D --> E[Structured JSON summary<br/>flagged windows + scores]
    E --> F[llm_client.py]
    F -->|grounded prompt, JSON only| G[LLM provider<br/>OpenRouter / Groq / Featherless.ai]
    G --> H[Streamlit UI<br/>report + Q&A chat]
    E --> H
```

**Pipeline stages:**

1. **`eeg_data.py`** — loads EEG either from an uploaded CSV (real recordings) or a physiologically-inspired synthetic generator (mixed delta/theta/alpha/beta/gamma sinusoids + pink noise, with an optional injected spike-wave burst for demoing anomaly detection without needing a dataset download).
2. **`signal_processing.py`** — slides a configurable window across each channel, computes power spectral density via `scipy.signal.welch`, integrates band power per canonical EEG band, and flags windows whose total power is a robust outlier (median/MAD z-score) relative to that channel's own baseline. Outputs a compact JSON summary.
3. **`llm_client.py`** — provider-agnostic wrapper around any OpenAI-compatible `/v1/chat/completions` endpoint (OpenRouter, Groq, Featherless.ai). The system prompt instructs the model to ground every claim in the JSON summary, never invent timestamps/channels/values, and state the tool's non-diagnostic limitation up front.
4. **`app.py`** — Streamlit UI: raw trace viewer, anomaly-score-over-time chart, flagged-window table, one-click LLM report generation, and a grounded Q&A chat.

## Setup

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY=your_key_here   # or paste it into the sidebar at runtime
streamlit run app.py
```

Open `http://localhost:8501`. Use the synthetic demo (default) to see the full pipeline immediately, or upload a CSV of real EEG (rows = samples, columns = channels).

Get a free, card-free API key at [openrouter.ai/keys](https://openrouter.ai/keys) (sign in with Google/GitHub) and pick a `:free`-tier model — no payment method required. Groq (`console.groq.com/keys`) and Featherless.ai are also supported; switch providers in the sidebar.

## What was hard

- **Grounding, not just prompting.** The main design constraint was making sure the LLM's report and chat answers are traceable to actual computed numbers, not generic EEG knowledge from pretraining. Solved by passing the full structured JSON as the only data context and instructing the model to refuse questions the data can't answer.
- **Anomaly thresholding without labeled data.** Used a per-channel robust z-score (median/MAD) instead of a fixed amplitude threshold, since raw EEG amplitude varies a lot by channel and setup — this generalizes better across recordings than a hardcoded cutoff.
- **Sponsor API access friction.** Featherless.ai's signup required a card despite the hackathon advertising free credits, which would have blocked the whole AI-integration layer. Rather than block on it, `llm_client.py` was built provider-agnostic against the OpenAI-compatible chat completions shape, so swapping in OpenRouter (card-free OAuth signup, free-tier models) took a config change, not a rewrite.
- **Demo-ability without a dataset dependency.** Real EEG datasets (e.g. CHB-MIT) are large downloads that are risky under hackathon time/network pressure, so the synthetic generator produces a realistic multi-band signal with a reproducible injected anomaly, while still supporting real CSV uploads for anyone who has actual recordings.

## Stack

Python, NumPy, SciPy (`welch` PSD), Streamlit, Plotly, Featherless.ai (chat completions API).

## Citations / references

- Welch, P. (1967). *The use of fast Fourier transform for the estimation of power spectra*. IEEE Transactions on Audio and Electroacoustics.
- Standard clinical EEG frequency bands (delta 0.5–4 Hz, theta 4–8 Hz, alpha 8–13 Hz, beta 13–30 Hz, gamma 30–45 Hz).
- Featherless.ai API docs: https://featherless.ai
