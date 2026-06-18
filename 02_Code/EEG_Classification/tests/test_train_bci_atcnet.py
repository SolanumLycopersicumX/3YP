from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from scipy.io import savemat


MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import train_bci_atcnet as trainer
from ATCNet_model import ATCNet


def test_load_bci_subject_dependent_converts_labels_to_zero_based(tmp_path):
    train_x = np.random.randn(8, 22, 1000).astype(np.float32)
    test_x = np.random.randn(4, 22, 1000).astype(np.float32)
    train_y = np.array([[1], [2], [3], [4], [1], [2], [3], [4]], dtype=np.uint8)
    test_y = np.array([[4], [3], [2], [1]], dtype=np.uint8)
    savemat(tmp_path / "A01T.mat", {"data": train_x, "label": train_y})
    savemat(tmp_path / "A01E.mat", {"data": test_x, "label": test_y})

    X_train, y_train, X_test, y_test = trainer.load_bci_subject_dependent(
        tmp_path,
        dataset="A",
        subject=1,
    )

    assert X_train.shape == (8, 22, 1000)
    assert X_test.shape == (4, 22, 1000)
    assert X_train.dtype == np.float32
    assert y_train.tolist() == [0, 1, 2, 3, 0, 1, 2, 3]
    assert y_test.tolist() == [3, 2, 1, 0]


def test_extract_official_epochs_uses_trial_start_offset_and_labels():
    continuous = np.arange(2 * 40, dtype=np.float32).reshape(2, 40)
    trial_starts = np.array([4, 20], dtype=np.int64)
    labels = np.array([[1], [4]], dtype=np.uint8)

    epochs, y = trainer._extract_epochs_from_continuous(
        continuous,
        trial_starts,
        labels,
        start_offset=3,
        n_samples=5,
    )

    assert epochs.shape == (2, 2, 5)
    np.testing.assert_array_equal(epochs[0], continuous[:, 7:12])
    np.testing.assert_array_equal(epochs[1], continuous[:, 23:28])
    assert y.tolist() == [0, 3]


def test_official_standardization_is_per_channel_per_timepoint():
    X_train = np.array(
        [
            [[1, 10, 100], [2, 20, 200]],
            [[3, 14, 140], [6, 28, 280]],
            [[5, 18, 180], [10, 36, 360]],
        ],
        dtype=np.float32,
    )
    X_test = np.array([[[7, 22, 220], [14, 44, 440]]], dtype=np.float32)

    train_z, test_z = trainer._standardize_official(X_train, X_test)

    np.testing.assert_allclose(train_z.mean(axis=0), 0.0, atol=1e-6)
    np.testing.assert_allclose(train_z.std(axis=0), 1.0, atol=1e-6)
    expected_test = (X_test - X_train.mean(axis=0, keepdims=True)) / X_train.std(
        axis=0,
        keepdims=True,
    )
    np.testing.assert_allclose(test_z, expected_test, atol=1e-6)


def test_bci_atcnet_parser_and_model_for_iv2a():
    args = trainer.parse_args([
        "--dataset", "A",
        "--subjects", "1", "2",
        "--target-samples", "1000",
        "--pool-size1", "8",
        "--pool-size", "7",
        "--n-windows", "5",
        "--attention", "mha",
        "--fuse", "average",
    ])

    model = trainer._build_model(args, n_channels=22, n_classes=4, device=torch.device("cpu"))
    features, logits = model(torch.randn(2, 1, 22, 1000))

    assert args.subjects == [1, 2]
    assert isinstance(model, ATCNet)
    assert features.shape == (2, 5, 32)
    assert logits.shape == (2, 4)


def test_bci_atcnet_parser_exposes_official_gdf_path():
    args = trainer.parse_args(["--source", "gdf"])

    assert args.source == "gdf"
    assert args.target_samples == 1125
    assert args.crop_start_sec == 1.5
    assert args.scheduler == "plateau"
    assert args.augment is False


def test_resolve_device_rejects_requested_cuda_when_unavailable(monkeypatch):
    args = trainer.parse_args(["--device", "cuda"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA was requested"):
        trainer._resolve_device(args)
