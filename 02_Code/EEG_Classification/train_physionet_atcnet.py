#!/usr/bin/env python3
"""Train a PyTorch ATCNet baseline on PhysioNet EEGMMIDB."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

_ROOT = Path(__file__).resolve().parent.parent
_HERE = Path(__file__).resolve().parent
_UTILS = _ROOT / "Utils"
for _path in (_ROOT, _HERE, _UTILS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from ATCNet_model import ATCNet
from ctnet_windowing import validate_epoch_window


TARGET_SAMPLES = 1000
DATASET_TYPE = "P"
N_CLASSES = 4


def _ensure_runtime_cache_dirs() -> None:
    """Avoid MNE/Matplotlib cache failures in sandboxed or headless runs."""
    os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
    Path(os.environ["NUMBA_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)


def _load_ctnet_training_helpers():
    """Load shared PhysioNet data/training helpers after cache dirs are set."""
    _ensure_runtime_cache_dirs()
    import train_physionet_ctnet as helpers

    return helpers


def _build_model(args, n_channels: int, device: torch.device) -> ATCNet:
    """Build the ATCNet baseline."""
    model = ATCNet(
        n_channels=n_channels,
        n_classes=N_CLASSES,
        n_times=args.target_samples,
        f1=args.f1,
        D=args.D,
        kernel_size=args.kernel_size,
        pool_size1=args.pool_size1,
        pool_size=args.pool_size,
        n_windows=args.n_windows,
        attention=args.attention,
        fuse=args.fuse,
        att_heads=args.att_heads,
        tcn_filters=args.tcn_filters,
        tcn_depth=args.tcn_depth,
        tcn_kernel_size=args.tcn_kernel_size,
        dropout=args.dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("\n  Model: ATCNet full-core PyTorch baseline")
    print(
        f"    f1={args.f1}, D={args.D}, kernel={args.kernel_size}, "
        f"pool=({args.pool_size1},{args.pool_size})"
    )
    print(
        f"    windows={args.n_windows}, attention={args.attention}, "
        f"fuse={args.fuse}, att_heads={args.att_heads}"
    )
    print(
        f"    tcn_filters={args.tcn_filters}, tcn_depth={args.tcn_depth}, "
        f"tcn_kernel={args.tcn_kernel_size}"
    )
    print(f"    channels={n_channels}, classes={N_CLASSES}")
    print(f"    Parameters: {n_params:,}")
    return model


def train_pool_mode(subjects: list[int], args, device: torch.device):
    """Pool all subjects, random 80/20 split, train one ATCNet model."""
    helpers = _load_ctnet_training_helpers()

    data, labels, subject_ids = helpers.load_physionet_subjects(
        subjects,
        bandpass=args.filter,
        tmin=args.tmin,
        tmax=args.tmax,
        target_samples=args.target_samples,
        verbose=True,
    )

    X_train, X_test, y_train, y_test, sid_train, sid_test = train_test_split(
        data, labels, subject_ids, test_size=0.2, stratify=labels, random_state=42
    )

    mean, std = X_train.mean(), X_train.std()
    X_train_norm = (X_train - mean) / (std + 1e-8)
    X_test_norm = (X_test - mean) / (std + 1e-8)

    print(f"\n  Train: {len(X_train_norm)}, Test: {len(X_test_norm)}")

    model = _build_model(args, 64, device)

    test_ds = TensorDataset(
        torch.from_numpy(np.expand_dims(X_test_norm, 1)).float(),
        torch.from_numpy(y_test).long(),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    best_model, history = helpers._train_loop(
        model, X_train_norm, y_train, test_loader, device, args, label="ATCNet-Pool"
    )

    out_dir = args.output_dir / "pool"
    out_dir.mkdir(parents=True, exist_ok=True)

    loaded_subs = sorted(set(subject_ids.tolist()))
    _save_model(best_model, out_dir / "model_pool.pth", args, loaded_subs, mean, std)
    helpers._evaluate_and_save(best_model, test_loader, device, out_dir, "pool", y_test)
    helpers._plot_history(history, out_dir, "atcnet_pool")

    with open(out_dir / "norm_params.json", "w") as f:
        json.dump({"mean": float(mean), "std": float(std)}, f)

    test_subs = sorted(set(sid_test.tolist()))
    helpers._per_subject_eval(
        best_model,
        X_test_norm,
        y_test,
        sid_test,
        test_subs,
        device,
        out_dir,
        "pool_per_subject",
    )

    return history


def _save_model(model: ATCNet, path: Path, args, subjects: list[int], mean, std) -> None:
    """Save model and ATCNet metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model, path)

    meta = {
        "architecture": "ATCNet_full_core_pytorch",
        "dataset": "PhysioNet_EEGMMIDB",
        "dataset_type": DATASET_TYPE,
        "n_channels": 64,
        "n_times": args.target_samples,
        "n_classes": N_CLASSES,
        "tmin": args.tmin,
        "tmax": args.tmax,
        "window_duration": args.window_duration,
        "class_map": {"0": "left", "1": "right", "2": "hands/up", "3": "feet/down"},
        "f1": args.f1,
        "D": args.D,
        "kernel_size": args.kernel_size,
        "pool_size1": args.pool_size1,
        "pool_size": args.pool_size,
        "n_windows": args.n_windows,
        "attention": args.attention,
        "fuse": args.fuse,
        "att_heads": args.att_heads,
        "tcn_filters": args.tcn_filters,
        "tcn_depth": args.tcn_depth,
        "tcn_kernel_size": args.tcn_kernel_size,
        "dropout": args.dropout,
        "n_subjects": len(subjects),
        "subjects": subjects,
        "norm_mean": float(mean),
        "norm_std": float(std),
        "augment": args.augment,
        "n_aug": args.n_aug,
        "n_seg": args.n_seg,
    }
    with open(path.with_suffix(".json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"  Model saved: {path}")


def parse_args(argv: Sequence[str] | None = None):
    p = argparse.ArgumentParser(
        description="Train PyTorch ATCNet on PhysioNet EEGMMIDB (4-class MI)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    p.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
    p.add_argument("--mode", choices=["pool"], default="pool")
    p.add_argument("--filter", action="store_true", default=True)
    p.add_argument("--no-filter", dest="filter", action="store_false")

    g = p.add_argument_group("Data window")
    g.add_argument("--tmin", type=float, default=-0.5)
    g.add_argument("--tmax", type=float, default=4.0)
    g.add_argument("--target-samples", type=int, default=TARGET_SAMPLES)

    g = p.add_argument_group("Model architecture")
    g.add_argument("--f1", type=int, default=16)
    g.add_argument("--D", type=int, default=2)
    g.add_argument("--kernel-size", type=int, default=64)
    g.add_argument("--pool-size1", type=int, default=8)
    g.add_argument("--pool-size", type=int, default=7)
    g.add_argument("--n-windows", type=int, default=5)
    g.add_argument("--attention", choices=["mha", "mhla", "se", "cbam", "none"],
                   default="mha")
    g.add_argument("--fuse", choices=["average", "concat"], default="average")
    g.add_argument("--att-heads", type=int, default=2)
    g.add_argument("--tcn-filters", type=int, default=32)
    g.add_argument("--tcn-depth", type=int, default=2)
    g.add_argument("--tcn-kernel-size", type=int, default=4)
    g.add_argument("--dropout", type=float, default=0.3)

    g = p.add_argument_group("Training")
    g.add_argument("--epochs", type=int, default=800)
    g.add_argument("--batch-size", type=int, default=128)
    g.add_argument("--lr", type=float, default=0.0005)
    g.add_argument("--patience", type=int, default=120)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--augment", action="store_true", default=True)
    g.add_argument("--no-augment", dest="augment", action="store_false")
    g.add_argument("--n-aug", type=int, default=3)
    g.add_argument("--n-seg", type=int, default=8)

    g = p.add_argument_group("Output")
    g.add_argument(
        "--output-dir",
        type=Path,
        default=_ROOT / "outputs" / "physionet_atcnet",
    )

    return p.parse_args(argv)


def main() -> None:
    _ensure_runtime_cache_dirs()
    args = parse_args()
    helpers = _load_ctnet_training_helpers()

    if not helpers.MNE_AVAILABLE:
        print("MNE is required: pip install mne")
        sys.exit(1)

    args.window_duration = validate_epoch_window(args.tmin, args.tmax)
    if args.target_samples <= 0:
        raise ValueError("--target-samples must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("  ATCNet Training on PhysioNet EEGMMIDB")
    print("=" * 60)
    print(f"  Mode:      {args.mode}")
    print(f"  Subjects:  {len(args.subjects)} ({min(args.subjects)}-{max(args.subjects)})")
    print(f"  Device:    {device}")
    print(f"  Epochs:    {args.epochs}")
    print(f"  Batch:     {args.batch_size}")
    print(f"  LR:        {args.lr}")
    print(f"  Patience:  {args.patience}")
    print(
        f"  Window:    {args.tmin:.2f}s to {args.tmax:.2f}s "
        f"({args.window_duration:.2f}s), {args.target_samples} samples"
    )
    print(f"  Filter:    {'8-30 Hz' if args.filter else 'off'}")
    print(f"  Augment:   {args.augment} (n_aug={args.n_aug}, n_seg={args.n_seg})")
    print(f"  Output:    {args.output_dir}")
    print("=" * 60)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if args.mode == "pool":
        train_pool_mode(args.subjects, args, device)

    total = time.time() - t0
    print(f"\nTotal time: {datetime.timedelta(seconds=int(total))}")
    print("Done!")


if __name__ == "__main__":
    main()
