from pathlib import Path
import sys


MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from eeg_stream_windowing import sliding_wait_seconds, validate_sliding_window


def test_sliding_wait_uses_missing_window_on_first_read():
    wait = sliding_wait_seconds(
        window_sec=4.0,
        stride_sec=1.0,
        sampling_rate=250.0,
        available_samples=0,
        initialized=False,
    )

    assert wait == 4.5


def test_sliding_wait_uses_stride_after_initial_window():
    wait = sliding_wait_seconds(
        window_sec=4.0,
        stride_sec=1.0,
        sampling_rate=250.0,
        available_samples=1000,
        initialized=True,
    )

    assert wait == 1.0


def test_validate_sliding_window_rejects_stride_longer_than_window():
    try:
        validate_sliding_window(window_sec=4.0, stride_sec=5.0)
    except ValueError as exc:
        assert "stride_sec must be less than or equal to window_sec" in str(exc)
    else:
        raise AssertionError("stride longer than window should be rejected")
