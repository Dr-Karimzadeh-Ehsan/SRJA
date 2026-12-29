"""Retained common IQ processing kernels, independent of all source policies.

Source: supplied CW_ACK_LA/uclada IQ and chronological-splitting utilities.
The final nine-resource pipeline passes offsets explicitly.
"""
from typing import Any
import numpy as np
from uclada.common import digest
OFFSETS_HZ=np.arange(-800000,800001,200000)

def subband_power(
    samples: np.ndarray,
    sample_rate_hz: float,
    fft_size: int = 1024,
    offsets_hz: np.ndarray = OFFSETS_HZ,
    bandwidth_hz: float = 180000,
    batch_slots: int = 512,
) -> np.ndarray:
    """Hann-windowed integrated PSD, same sample window for every subband.

    Output units: squared stored IQ units. No absolute power calibration is assumed.
    """
    if sample_rate_hz <= 0 or fft_size < 8 or bandwidth_hz <= 0:
        raise ValueError("Positive sample rate, FFT size and subband width required")
    edges = np.c_[offsets_hz - bandwidth_hz / 2, offsets_hz + bandwidth_hz / 2]
    if np.any(np.abs(edges) >= sample_rate_hz / 2):
        raise ValueError("Requested subband exceeds sampled Nyquist bandwidth")
    if any(max(a[0], b[0]) < min(a[1], b[1]) for i, a in enumerate(edges) for b in edges[i + 1 :]):
        raise ValueError("Allocation subbands must be disjoint")
    slots = len(samples) // fft_size
    frequencies = np.fft.fftshift(np.fft.fftfreq(fft_size, 1 / sample_rate_hz))
    masks = [(frequencies >= low) & (frequencies < high) for low, high in edges]
    if any(not m.any() for m in masks):
        raise ValueError("Frequency resolution cannot support requested subbands")
    window = np.hanning(fft_size)
    normalization = sample_rate_hz * float(np.sum(window**2))
    delta_f = sample_rate_hz / fft_size
    output = np.empty((slots, len(offsets_hz)), dtype=np.float64)
    for start in range(0, slots, batch_slots):
        stop = min(slots, start + batch_slots)
        blocks = np.asarray(samples[start * fft_size : stop * fft_size]).reshape(-1, fft_size)
        transformed = np.fft.fftshift(np.fft.fft(blocks * window, axis=1), axes=1)
        psd = np.abs(transformed) ** 2 / normalization
        output[start:stop] = np.stack([psd[:, m].sum(axis=1) * delta_f for m in masks], axis=1)
    return output

def fit_occupancy(
    power_db: np.ndarray,
    train_indices: np.ndarray,
    margin_db: float = 6.0,
    method: str = "global_lower_quantile",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Prespecified energy proxy calibration using training only, with explicit assumptions.

    A shared robust low-power level assumes at least one quiet frequency/time region.
    Constant signals on all subbands can invalidate that assumption. Report sensitivity.
    """
    if not len(train_indices) or not np.isfinite(power_db[train_indices]).all():
        raise ValueError("Finite training powers required")
    training = power_db[train_indices]
    if method == "global_lower_quantile":
        floor = np.full(power_db.shape[1], float(np.quantile(training, 0.1)))
    elif method == "per_channel_lower_quantile":
        floor = np.quantile(training, 0.1, axis=0)
    else:
        raise ValueError("Unknown threshold calibration method")
    thresholds = floor + margin_db
    labels = (power_db >= thresholds).astype(np.int8)
    calibration = {
        "fit_split": "train",
        "fit_indices_sha256": digest(train_indices),
        "margin_db": margin_db,
        "method": method,
        "noise_proxy_relative_db": floor.tolist(),
        "threshold_relative_db": thresholds.tolist(),
        "assumption": "A quiet region exists in training; this is a statistical noise proxy, not an independent RF noise calibration",
        "ground_truth_kind": "threshold_measurement_proxy",
        "training_busy_fraction": labels[train_indices].mean(axis=0).tolist(),
        "training_state_changes": np.sum(np.diff(labels[train_indices], axis=0) != 0, axis=0).tolist(),
    }
    return labels, calibration

def chronological_split(length: int, embargo: int = 20) -> dict[str, np.ndarray]:
    a, b = int(length * 0.6), int(length * 0.8)
    if a <= embargo or b - a <= 2 * embargo or length - b <= embargo:
        raise ValueError("Insufficient observations for embargoed chronological splits")
    return {
        "train": np.arange(0, a - embargo),
        "validation": np.arange(a + embargo, b - embargo),
        "test": np.arange(b + embargo, length),
    }
