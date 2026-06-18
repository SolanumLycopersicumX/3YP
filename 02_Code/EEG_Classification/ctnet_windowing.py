"""Window-size helpers for PhysioNet CTNet experiments."""

from __future__ import annotations


def validate_epoch_window(tmin: float, tmax: float) -> float:
    """Validate an epoch window and return its duration in seconds."""
    duration = float(tmax) - float(tmin)
    if duration <= 0:
        raise ValueError("tmax must be greater than tmin")
    return duration


def compute_ctnet_flatten(
    n_times: int,
    *,
    f1: int,
    D: int,
    pool1: int,
    pool2: int,
) -> int:
    """Compute CTNet flattened classifier input width for a time length."""
    if n_times <= 0:
        raise ValueError("n_times must be positive")
    if f1 <= 0 or D <= 0:
        raise ValueError("f1 and D must be positive")
    if pool1 <= 0 or pool2 <= 0:
        raise ValueError("pool sizes must be positive")

    temporal_width = (int(n_times) // int(pool1)) // int(pool2)
    if temporal_width <= 0:
        raise ValueError("n_times is too short for the CTNet pooling configuration")

    return int(f1) * int(D) * temporal_width
