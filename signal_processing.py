"""Windowed band-power extraction and energy-based anomaly scoring for EEG.

This is the "real computation" layer: every number the LLM later narrates
is produced here, not invented by the model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import welch

BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


@dataclass
class WindowFeatures:
    start_s: float
    end_s: float
    channel: str
    band_power: dict[str, float]
    total_power: float
    anomaly_score: float
    is_anomalous: bool


@dataclass
class AnalysisResult:
    sfreq: float
    channel_names: list[str]
    window_s: float
    windows: list[WindowFeatures] = field(default_factory=list)

    def anomalous_windows(self) -> list[WindowFeatures]:
        return [w for w in self.windows if w.is_anomalous]

    def summary_json(self) -> dict:
        """Compact structured summary safe to hand to an LLM as grounding context."""
        by_channel: dict[str, list[dict]] = {}
        for w in self.windows:
            by_channel.setdefault(w.channel, []).append({
                "start_s": round(w.start_s, 2),
                "end_s": round(w.end_s, 2),
                "band_power": {k: round(v, 3) for k, v in w.band_power.items()},
                "total_power": round(w.total_power, 3),
                "anomaly_score": round(w.anomaly_score, 3),
                "is_anomalous": w.is_anomalous,
            })
        return {
            "sfreq_hz": self.sfreq,
            "window_s": self.window_s,
            "channels": self.channel_names,
            "n_anomalous_windows": len(self.anomalous_windows()),
            "anomalous_windows": [
                {
                    "channel": w.channel,
                    "start_s": round(w.start_s, 2),
                    "end_s": round(w.end_s, 2),
                    "anomaly_score": round(w.anomaly_score, 3),
                    "dominant_band": max(w.band_power, key=w.band_power.get),
                }
                for w in self.anomalous_windows()
            ],
            "per_channel_windows": by_channel,
        }


def _band_power(freqs: np.ndarray, psd: np.ndarray, band: tuple[float, float]) -> float:
    lo, hi = band
    mask = (freqs >= lo) & (freqs <= hi)
    if not np.any(mask):
        return 0.0
    return float(np.trapezoid(psd[mask], freqs[mask]))


def analyze(
    signal: np.ndarray,
    sfreq: float,
    channel_names: list[str],
    window_s: float = 4.0,
    z_threshold: float = 2.5,
) -> AnalysisResult:
    """Slide a window across each channel, compute band powers, and flag
    windows whose total power deviates > z_threshold std devs from that
    channel's own baseline (median/MAD-based z-score, robust to outliers).
    """
    n_samples, n_channels = signal.shape
    win_len = max(int(window_s * sfreq), 8)
    n_windows = n_samples // win_len

    result = AnalysisResult(sfreq=sfreq, channel_names=channel_names, window_s=window_s)

    for ch in range(n_channels):
        ch_name = channel_names[ch] if ch < len(channel_names) else f"Ch{ch+1}"
        raw_windows = []
        total_powers = []

        for wi in range(n_windows):
            seg = signal[wi * win_len:(wi + 1) * win_len, ch]
            freqs, psd = welch(seg, fs=sfreq, nperseg=min(len(seg), 256))
            band_power = {b: _band_power(freqs, psd, rng) for b, rng in BANDS.items()}
            total_power = float(sum(band_power.values()))
            raw_windows.append((wi, band_power, total_power))
            total_powers.append(total_power)

        total_powers_arr = np.array(total_powers)
        median = np.median(total_powers_arr)
        mad = np.median(np.abs(total_powers_arr - median)) + 1e-9
        robust_std = mad * 1.4826  # MAD -> std equivalent for normal data

        for wi, band_power, total_power in raw_windows:
            z = (total_power - median) / robust_std
            result.windows.append(WindowFeatures(
                start_s=wi * window_s,
                end_s=(wi + 1) * window_s,
                channel=ch_name,
                band_power=band_power,
                total_power=total_power,
                anomaly_score=float(z),
                is_anomalous=bool(z > z_threshold),
            ))

    return result
