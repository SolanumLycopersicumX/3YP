"""Timing helpers for overlapping EEG control windows."""

from __future__ import annotations


def validate_sliding_window(window_sec: float, stride_sec: float) -> tuple[float, float]:
    """Validate sliding-window timing values."""
    window = float(window_sec)
    stride = float(stride_sec)
    if window <= 0:
        raise ValueError("window_sec must be positive")
    if stride <= 0:
        raise ValueError("stride_sec must be positive")
    if stride > window:
        raise ValueError("stride_sec must be less than or equal to window_sec")
    return window, stride


def sliding_wait_seconds(
    *,
    window_sec: float,
    stride_sec: float,
    sampling_rate: float,
    available_samples: int,
    initialized: bool,
    margin_sec: float = 0.5,
) -> float:
    """Return how long to wait before reading the latest overlapping window."""
    window, stride = validate_sliding_window(window_sec, stride_sec)
    if sampling_rate <= 0:
        raise ValueError("sampling_rate must be positive")
    if margin_sec < 0:
        raise ValueError("margin_sec must be non-negative")

    if initialized:
        return stride

    needed_samples = int(window * sampling_rate)
    missing_samples = max(0, needed_samples - int(available_samples))
    return missing_samples / float(sampling_rate) + margin_sec
