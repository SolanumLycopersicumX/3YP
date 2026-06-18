from pathlib import Path
import sys


MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import train_physionet_ctnet as trainer
from ctnet_windowing import compute_ctnet_flatten, validate_epoch_window


def test_compute_ctnet_flatten_matches_existing_1000_sample_model():
    assert compute_ctnet_flatten(1000, f1=20, D=2, pool1=8, pool2=8) == 600


def test_compute_ctnet_flatten_supports_2s_500_sample_model():
    assert compute_ctnet_flatten(500, f1=20, D=2, pool1=8, pool2=8) == 280


def test_validate_epoch_window_rejects_non_positive_duration():
    try:
        validate_epoch_window(tmin=2.0, tmax=2.0)
    except ValueError as exc:
        assert "tmax must be greater than tmin" in str(exc)
    else:
        raise AssertionError("validate_epoch_window should reject zero-duration windows")


def test_physionet_ctnet_parser_exposes_checkpoint_monitor(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_physionet_ctnet.py",
            "--monitor",
            "val_kappa",
            "--output-dir",
            str(tmp_path),
        ],
    )

    args = trainer.parse_args()

    assert args.monitor == "val_kappa"
    assert args.output_dir == tmp_path


def test_monitor_improvement_minimizes_loss_and_maximizes_scores():
    assert trainer._initial_monitor_best("val_loss") == float("inf")
    assert trainer._initial_monitor_best("val_acc") == -float("inf")
    assert trainer._initial_monitor_best("val_kappa") == -float("inf")

    assert trainer._monitor_improved("val_loss", current=0.9, best=1.0)
    assert not trainer._monitor_improved("val_loss", current=1.0, best=1.0)
    assert not trainer._monitor_improved("val_loss", current=1.1, best=1.0)

    assert trainer._monitor_improved("val_acc", current=0.51, best=0.5)
    assert not trainer._monitor_improved("val_acc", current=0.5, best=0.5)
    assert not trainer._monitor_improved("val_acc", current=0.49, best=0.5)

    assert trainer._monitor_improved("val_kappa", current=0.12, best=0.1)
    assert not trainer._monitor_improved("val_kappa", current=0.1, best=0.1)
    assert not trainer._monitor_improved("val_kappa", current=0.08, best=0.1)
