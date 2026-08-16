"""EEG data sourcing: synthetic generator + CSV loader.

Synthetic mode exists so the demo runs with zero external dataset downloads
(useful under hackathon time pressure / flaky connectivity). Real recordings
can be analyzed by uploading a CSV of shape (n_samples, n_channels).
"""
from __future__ import annotations

import numpy as np

BAND_CENTERS_HZ = {
    "delta": 2.0,
    "theta": 6.0,
    "alpha": 10.5,
    "beta": 21.5,
    "gamma": 37.5,
}

DEFAULT_CHANNEL_NAMES = ["Fp1", "Fp2", "C3", "C4", "O1", "O2"]


def generate_synthetic_eeg(
    duration_s: float = 120.0,
    sfreq: float = 256.0,
    n_channels: int = 6,
    seed: int = 7,
    inject_anomaly: bool = True,
    anomaly_start_s: float = 70.0,
    anomaly_duration_s: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build multi-band synthetic EEG with an optional seizure-like burst.

    Returns (signal[n_samples, n_channels], t[n_samples], channel_names).
    """
    rng = np.random.default_rng(seed)
    n_samples = int(duration_s * sfreq)
    t = np.arange(n_samples) / sfreq
    channel_names = DEFAULT_CHANNEL_NAMES[:n_channels] or [f"Ch{i+1}" for i in range(n_channels)]

    signal = np.zeros((n_samples, n_channels))
    for ch in range(n_channels):
        trace = np.zeros(n_samples)
        for band, center in BAND_CENTERS_HZ.items():
            amp = {
                "delta": 18.0, "theta": 10.0, "alpha": 14.0, "beta": 6.0, "gamma": 2.0,
            }[band]
            phase = rng.uniform(0, 2 * np.pi)
            freq_jitter = center + rng.normal(0, 0.3)
            trace += amp * np.sin(2 * np.pi * freq_jitter * t + phase)
        # 1/f-ish pink noise approximation via filtered white noise
        white = rng.normal(0, 8.0, n_samples)
        pink = np.cumsum(white)
        pink = pink - np.mean(pink)
        pink = pink / (np.std(pink) + 1e-9) * 6.0
        trace += pink
        signal[:, ch] = trace

    if inject_anomaly:
        start = int(anomaly_start_s * sfreq)
        end = int((anomaly_start_s + anomaly_duration_s) * sfreq)
        end = min(end, n_samples)
        burst_t = t[start:end]
        # rhythmic high-amplitude spike-wave pattern, spreading across channels
        spike_freq = 3.5
        for ch in range(n_channels):
            spread = 0.4 + 0.6 * (ch / max(n_channels - 1, 1))
            envelope = np.hanning(end - start)
            burst = (
                spread * 60.0 * envelope *
                np.sign(np.sin(2 * np.pi * spike_freq * burst_t))
            )
            signal[start:end, ch] += burst

    return signal, t, channel_names


def load_csv_eeg(file_obj, sfreq: float = 256.0) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load EEG from an uploaded CSV: rows = samples, columns = channels (optional header)."""
    import io
    import csv as _csv

    raw = file_obj.read()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="ignore")
    reader = _csv.reader(io.StringIO(raw))
    rows = list(reader)
    if not rows:
        raise ValueError("Empty CSV file")

    header = rows[0]
    try:
        [float(x) for x in header]
        data_rows = rows
        channel_names = [f"Ch{i+1}" for i in range(len(header))]
    except ValueError:
        data_rows = rows[1:]
        channel_names = header

    data = np.array([[float(x) for x in r] for r in data_rows if r])
    n_samples = data.shape[0]
    t = np.arange(n_samples) / sfreq
    return data, t, channel_names
