import streamlit as st
import plotly.graph_objects as go

from eeg_data import generate_synthetic_eeg, load_csv_eeg
from signal_processing import analyze
from llm_client import LLMClient, PROVIDERS, DEFAULT_PROVIDER

st.set_page_config(page_title="NeuroSignal", layout="wide")
st.title("NeuroSignal — grounded AI interpretation of EEG data")
st.caption(
    "A deterministic signal-processing pipeline extracts band-power features and "
    "flags anomalous windows; an LLM (Featherless.ai, OpenRouter, or Groq) narrates "
    "only what the pipeline computed. Research/educational tool — not a diagnostic device."
)

with st.sidebar:
    st.header("Data")
    source = st.radio("EEG source", ["Synthetic demo", "Upload CSV"])
    if source == "Synthetic demo":
        duration_s = st.slider("Duration (s)", 30, 300, 120, step=10)
        inject_anomaly = st.checkbox("Inject seizure-like burst", value=True)
    else:
        uploaded = st.file_uploader("CSV (rows=samples, cols=channels)", type=["csv"])
        sfreq_upload = st.number_input("Sampling rate (Hz)", value=256.0)

    st.header("Analysis")
    window_s = st.slider("Window size (s)", 1.0, 10.0, 4.0, step=0.5)
    z_threshold = st.slider("Anomaly z-threshold", 1.0, 5.0, 2.5, step=0.1)

    st.header("LLM provider")
    provider = st.selectbox(
        "Provider", list(PROVIDERS.keys()), index=list(PROVIDERS.keys()).index(DEFAULT_PROVIDER)
    )
    cfg = PROVIDERS[provider]
    st.caption(f"Free key (no card needed for OpenRouter): {cfg['signup_url']}")
    api_key = st.text_input("API key", type="password", help=f"Or set {cfg['env_var']} env var")
    model = st.text_input("Model", value=cfg["default_model"])

if "history" not in st.session_state:
    st.session_state.history = []
if "report" not in st.session_state:
    st.session_state.report = None

# --- Load data ---
signal = t = channel_names = None
if source == "Synthetic demo":
    signal, t, channel_names = generate_synthetic_eeg(
        duration_s=duration_s, inject_anomaly=inject_anomaly
    )
    sfreq = 256.0
elif uploaded is not None:
    signal, t, channel_names = load_csv_eeg(uploaded, sfreq=sfreq_upload)
    sfreq = sfreq_upload

if signal is None:
    st.info("Upload a CSV or use the synthetic demo to begin.")
    st.stop()

# --- Raw trace plot ---
st.subheader("Raw traces")
fig = go.Figure()
offset = 0
for ch in range(signal.shape[1]):
    fig.add_trace(go.Scatter(x=t, y=signal[:, ch] + offset, name=channel_names[ch], line=dict(width=1)))
    offset += 150
fig.update_layout(height=400, showlegend=True, xaxis_title="Time (s)", yaxis_title="Amplitude (offset stacked)")
st.plotly_chart(fig, use_container_width=True)

# --- Analysis ---
result = analyze(signal, sfreq, channel_names, window_s=window_s, z_threshold=z_threshold)
summary = result.summary_json()

st.subheader("Anomaly score over time")
fig2 = go.Figure()
for ch_name, windows in summary["per_channel_windows"].items():
    xs = [(w["start_s"] + w["end_s"]) / 2 for w in windows]
    ys = [w["anomaly_score"] for w in windows]
    fig2.add_trace(go.Scatter(x=xs, y=ys, name=ch_name, mode="lines+markers"))
fig2.add_hline(y=z_threshold, line_dash="dash", line_color="red", annotation_text="threshold")
fig2.update_layout(height=350, xaxis_title="Time (s)", yaxis_title="Anomaly z-score")
st.plotly_chart(fig2, use_container_width=True)

col1, col2 = st.columns([1, 1])
with col1:
    st.metric("Flagged anomalous windows", summary["n_anomalous_windows"])
with col2:
    st.metric("Channels analyzed", len(summary["channels"]))

if summary["anomalous_windows"]:
    st.subheader("Flagged windows")
    st.dataframe(summary["anomalous_windows"], use_container_width=True)

# --- LLM report ---
st.subheader(f"AI interpretation ({provider})")
if st.button("Generate report"):
    client = LLMClient(provider=provider, api_key=api_key, model=model)
    with st.spinner(f"Calling {provider}..."):
        try:
            st.session_state.report = client.generate_report(summary)
        except Exception as e:
            st.error(str(e))

if st.session_state.report:
    st.markdown(st.session_state.report)

st.subheader("Ask about this recording")
for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

question = st.chat_input("Ask a question grounded in the computed features...")
if question:
    st.session_state.history.append({"role": "user", "content": question})
    client = LLMClient(provider=provider, api_key=api_key, model=model)
    try:
        answer = client.answer_question(summary, st.session_state.history[:-1], question)
    except Exception as e:
        answer = f"Error: {e}"
    st.session_state.history.append({"role": "assistant", "content": answer})
    st.rerun()
