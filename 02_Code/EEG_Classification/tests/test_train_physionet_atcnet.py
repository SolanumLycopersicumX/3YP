from pathlib import Path
import sys

import torch


MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import train_physionet_atcnet as trainer
from ATCNet_model import ATCNet


def test_atcnet_training_parser_accepts_window_and_architecture_args(tmp_path):
    args = trainer.parse_args([
        "--subjects", "1", "2",
        "--tmin", "0.0",
        "--tmax", "4.0",
        "--target-samples", "1000",
        "--f1", "8",
        "--D", "2",
        "--pool-size1", "4",
        "--pool-size", "8",
        "--n-windows", "4",
        "--attention", "mha",
        "--fuse", "average",
        "--att-heads", "2",
        "--tcn-filters", "16",
        "--tcn-depth", "2",
        "--output-dir", str(tmp_path),
    ])

    assert args.subjects == [1, 2]
    assert args.tmin == 0.0
    assert args.tmax == 4.0
    assert args.target_samples == 1000
    assert args.pool_size1 == 4
    assert args.pool_size == 8
    assert args.n_windows == 4
    assert args.attention == "mha"
    assert args.fuse == "average"
    assert args.output_dir == tmp_path


def test_build_model_returns_atcnet_with_ctnet_compatible_forward_interface():
    args = trainer.parse_args([
        "--target-samples", "500",
        "--f1", "8",
        "--D", "2",
        "--kernel-size", "32",
        "--pool-size1", "4",
        "--pool-size", "8",
        "--n-windows", "3",
        "--attention", "mha",
        "--att-heads", "2",
        "--tcn-filters", "16",
        "--tcn-depth", "1",
    ])

    model = trainer._build_model(args, n_channels=8, device=torch.device("cpu"))
    features, logits = model(torch.randn(2, 1, 8, 500))

    assert isinstance(model, ATCNet)
    assert features.shape == (2, 3, 16)
    assert logits.shape == (2, trainer.N_CLASSES)
