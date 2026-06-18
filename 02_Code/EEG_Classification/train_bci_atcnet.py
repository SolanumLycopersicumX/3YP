#!/usr/bin/env python3
"""Train ATCNet on BCI Competition IV datasets with subject-dependent splits."""

from __future__ import annotations

import argparse
import datetime
import inspect
import json
import os
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy.io import loadmat
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle as sk_shuffle
from torch.utils.data import DataLoader, TensorDataset

_ROOT = Path(__file__).resolve().parent.parent
_HERE = Path(__file__).resolve().parent
_UTILS = _ROOT / "Utils"
for _path in (_ROOT, _HERE, _UTILS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from ATCNet_model import ATCNet
from utils import calMetrics


DATASET_CONFIGS = {
    "A": {
        "name": "BCI Competition IV-2a",
        "n_channels": 22,
        "n_classes": 4,
        "class_names": ["Left", "Right", "Feet", "Tongue"],
    },
    "B": {
        "name": "BCI Competition IV-2b",
        "n_channels": 3,
        "n_classes": 2,
        "class_names": ["Left", "Right"],
    },
}


def _mat_path(data_dir: Path, dataset: str, subject: int, split: str) -> Path:
    suffix = "T" if split == "train" else "E"
    return data_dir / f"{dataset}{subject:02d}{suffix}.mat"


def _load_mat_epoch_file(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"missing BCI mat file: {path}")
    mat = loadmat(path)
    data = np.asarray(mat["data"], dtype=np.float32)
    labels = _labels_zero_based(mat["label"])
    return data, labels


def _labels_zero_based(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels).reshape(-1).astype(np.int64)
    if labels.min() == 1:
        labels = labels - 1
    return labels


def _extract_epochs_from_continuous(
    continuous: np.ndarray,
    trial_starts: np.ndarray,
    labels: np.ndarray,
    *,
    start_offset: int,
    n_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract epochs using the official BCI2a trial-start crop convention."""
    data = np.asarray(continuous, dtype=np.float32)
    starts = np.asarray(trial_starts).reshape(-1).astype(np.int64)
    y = _labels_zero_based(labels)
    if len(starts) != len(y):
        raise ValueError(f"trial/label mismatch: {len(starts)} trial starts vs {len(y)} labels")

    epochs = np.empty((len(starts), data.shape[0], n_samples), dtype=np.float32)
    for idx, trial_start in enumerate(starts):
        start = int(trial_start) + int(start_offset)
        end = start + n_samples
        if start < 0 or end > data.shape[1]:
            raise ValueError(
                f"epoch {idx} is out of bounds: [{start}, {end}) for signal length {data.shape[1]}"
            )
        epochs[idx] = data[:, start:end]
    return epochs, y


def _standardize_official(
    X_train: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Match the official StandardScaler loop: one scaler per channel."""
    train = np.asarray(X_train, dtype=np.float32).copy()
    test = np.asarray(X_test, dtype=np.float32).copy()
    mean = train.mean(axis=0, keepdims=True)
    std = train.std(axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return (train - mean) / std, (test - mean) / std


def _patch_mne_gdf_reader_for_py313() -> None:
    """Patch MNE 1.5 GDF header parsing for NumPy/Python 3.13 scalar casting."""
    import mne.io.edf.edf as edf

    if getattr(edf, "_bci_gdf_py313_patched", False):
        return

    src = inspect.getsource(edf._read_gdf_header)
    replacements = {
        "event_sr = event_sr + sr[i] * 2 ** (i * 8)": (
            "event_sr = event_sr + int(sr[i]) * 2 ** (i * 8)"
        ),
        "n_events = n_events + ne[i] * 2 ** (i * 8)": (
            "n_events = n_events + int(ne[i]) * 2 ** (i * 8)"
        ),
        "event_sr = sr[0]": "event_sr = int(sr[0])",
        "n_events = ne[0]": "n_events = int(ne[0])",
        "np.clip(dur, 1, np.inf, out=dur)": (
            "np.clip(dur, 1, np.iinfo(dur.dtype).max, out=dur)"
        ),
    }
    for old, new in replacements.items():
        src = src.replace(old, new)
    exec(compile(src, edf.__file__, "exec"), edf.__dict__)
    edf._bci_gdf_py313_patched = True


def _load_bci2a_gdf_epoch_file(
    gdf_dir: Path,
    label_dir: Path,
    *,
    subject: int,
    split: str,
    crop_start_sec: float,
    n_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    suffix = "T" if split == "train" else "E"
    gdf_path = gdf_dir / f"A{subject:02d}{suffix}.gdf"
    label_path = label_dir / f"A{subject:02d}{suffix}.mat"
    if not gdf_path.exists():
        raise FileNotFoundError(f"missing BCI2a GDF file: {gdf_path}")
    if not label_path.exists():
        raise FileNotFoundError(f"missing BCI2a label file: {label_path}")

    os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
    _patch_mne_gdf_reader_for_py313()
    import mne

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="overflow encountered in scalar subtract")
        warnings.filterwarnings("ignore", message="Channel names are not unique.*")
        raw = mne.io.read_raw_gdf(str(gdf_path), preload=True, verbose="ERROR")

    for ch_name in ("EOG-left", "EOG-central", "EOG-right"):
        if ch_name in raw.info["ch_names"] and ch_name not in raw.info["bads"]:
            raw.info["bads"].append(ch_name)
    picks = mne.pick_types(
        raw.info,
        meg=False,
        eeg=True,
        eog=False,
        stim=False,
        exclude="bads",
    )
    if len(picks) != DATASET_CONFIGS["A"]["n_channels"]:
        raise ValueError(f"expected 22 EEG channels after EOG removal, got {len(picks)}")

    events, event_dict = mne.events_from_annotations(raw, verbose=False)
    event_ids = {str(name): int(value) for name, value in event_dict.items()}
    if "768" not in event_ids:
        raise ValueError(f"trial-start event 768 not found in {gdf_path}")
    trial_starts = events[events[:, 2] == event_ids["768"], 0]
    start_offset = int(round(crop_start_sec * float(raw.info["sfreq"])))
    labels = loadmat(label_path)["classlabel"]
    continuous = raw.get_data(picks=picks)
    return _extract_epochs_from_continuous(
        continuous,
        trial_starts,
        labels,
        start_offset=start_offset,
        n_samples=n_samples,
    )


def load_bci_subject_dependent(
    data_dir: Path | None = None,
    *,
    dataset: str,
    subject: int,
    source: str = "mat",
    gdf_dir: Path | None = None,
    label_dir: Path | None = None,
    crop_start_sec: float = 1.5,
    target_samples: int = 1125,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load one BCI subject as train-file/test-file split."""
    if source == "gdf":
        if dataset != "A":
            raise ValueError("GDF loading currently supports BCI Competition IV-2a only")
        if gdf_dir is None:
            gdf_dir = Path("06_Data/BCICIV_2a_gdf")
        if label_dir is None:
            label_dir = Path("06_Data/true_labels")
        train_data, train_labels = _load_bci2a_gdf_epoch_file(
            gdf_dir,
            label_dir,
            subject=subject,
            split="train",
            crop_start_sec=crop_start_sec,
            n_samples=target_samples,
        )
        test_data, test_labels = _load_bci2a_gdf_epoch_file(
            gdf_dir,
            label_dir,
            subject=subject,
            split="test",
            crop_start_sec=crop_start_sec,
            n_samples=target_samples,
        )
        return train_data, train_labels, test_data, test_labels

    if data_dir is None:
        data_dir = Path("08_Old_CTNet_Leftovers/CTNet/mymat_raw")
    train_data, train_labels = _load_mat_epoch_file(
        _mat_path(data_dir, dataset, subject, "train")
    )
    test_data, test_labels = _load_mat_epoch_file(
        _mat_path(data_dir, dataset, subject, "test")
    )
    return train_data, train_labels, test_data, test_labels


def interaug(
    data: np.ndarray,
    labels: np.ndarray,
    *,
    n_classes: int,
    n_aug: int,
    n_seg: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Segment recombination augmentation within each class."""
    n_ch = data.shape[1]
    n_times = data.shape[2]
    seg_len = n_times // n_seg
    desired = max(1, n_aug * max(1, batch_size // n_classes))
    aug_data_list = []
    aug_label_list = []

    for cls in range(n_classes):
        cls_data = data[labels == cls]
        if len(cls_data) == 0:
            continue
        n_records = min(desired, len(cls_data))
        tmp = np.zeros((n_records, n_ch, n_times), dtype=np.float32)
        for ri in range(n_records):
            for rj in range(n_seg):
                src_idx = np.random.randint(0, len(cls_data))
                s = rj * seg_len
                e = s + seg_len
                tmp[ri, :, s:e] = cls_data[src_idx, :, s:e]
        aug_data_list.append(tmp)
        aug_label_list.append(np.full(n_records, cls, dtype=np.int64))

    if not aug_data_list:
        return data[:0], labels[:0]

    aug_data = np.concatenate(aug_data_list)
    aug_labels = np.concatenate(aug_label_list)
    order = np.random.permutation(len(aug_data))
    return aug_data[order], aug_labels[order]


def _build_model(args, n_channels: int, n_classes: int, device: torch.device) -> ATCNet:
    model = ATCNet(
        n_channels=n_channels,
        n_classes=n_classes,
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
    print("\n  Model: ATCNet BCI subject-dependent")
    print(
        f"    f1={args.f1}, D={args.D}, kernel={args.kernel_size}, "
        f"pool=({args.pool_size1},{args.pool_size})"
    )
    print(
        f"    windows={args.n_windows}, attention={args.attention}, "
        f"fuse={args.fuse}, tcn_filters={args.tcn_filters}, tcn_depth={args.tcn_depth}"
    )
    print(f"    channels={n_channels}, classes={n_classes}, parameters={n_params:,}")
    return model


def _make_loader(
    data: np.ndarray,
    labels: np.ndarray,
    *,
    batch_size: int,
    shuffle: bool,
    pin_memory: bool,
) -> DataLoader:
    ds = TensorDataset(
        torch.from_numpy(np.expand_dims(data, 1)).float(),
        torch.from_numpy(labels).long(),
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=pin_memory,
    )


def _eval_loss_acc(
    model: ATCNet,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            _, logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += x.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def _predict(model: ATCNet, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for x, _ in loader:
            _, logits = model(x.to(device, non_blocking=True))
            preds.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(preds)


def train_one_subject(subject: int, args, device: torch.device) -> dict:
    cfg = DATASET_CONFIGS[args.dataset]
    X_train_raw, y_train_raw, X_test_raw, y_test = load_bci_subject_dependent(
        args.mat_dir,
        dataset=args.dataset,
        subject=subject,
        source=args.source,
        gdf_dir=args.gdf_dir,
        label_dir=args.label_dir,
        crop_start_sec=args.crop_start_sec,
        target_samples=args.target_samples,
    )

    if X_train_raw.shape[2] != args.target_samples or X_test_raw.shape[2] != args.target_samples:
        raise ValueError(
            f"expected {args.target_samples} samples, got "
            f"{X_train_raw.shape[2]} train and {X_test_raw.shape[2]} test"
        )

    if args.shuffle_loaded:
        X_train_raw, y_train_raw = sk_shuffle(X_train_raw, y_train_raw, random_state=args.seed)
        X_test_raw, y_test = sk_shuffle(X_test_raw, y_test, random_state=args.seed)

    if args.standardization == "official":
        X_train_all, X_test = _standardize_official(X_train_raw, X_test_raw)
        stratify = y_train_raw if args.val_stratify else None
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_all,
            y_train_raw,
            test_size=args.val_ratio,
            stratify=stratify,
            random_state=args.seed,
        )
    else:
        stratify = y_train_raw if args.val_stratify else None
        X_train_raw, X_val_raw, y_train, y_val = train_test_split(
            X_train_raw,
            y_train_raw,
            test_size=args.val_ratio,
            stratify=stratify,
            random_state=args.seed,
        )
        mean = X_train_raw.mean()
        std = X_train_raw.std()
        X_train = (X_train_raw - mean) / (std + 1e-8)
        X_val = (X_val_raw - mean) / (std + 1e-8)
        X_test = (X_test_raw - mean) / (std + 1e-8)

    model = _build_model(args, cfg["n_channels"], cfg["n_classes"], device)
    criterion = nn.CrossEntropyLoss().to(device)
    if args.optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    scheduler = None
    if args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=args.plateau_factor,
            patience=args.plateau_patience,
            min_lr=args.min_lr,
        )
    elif args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=args.scheduler_t0,
            T_mult=2,
            eta_min=args.min_lr,
        )

    val_loader = _make_loader(
        X_val,
        y_val,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )
    test_loader = _make_loader(
        X_test,
        y_test,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_state = None
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    no_improve = 0
    start = time.time()

    print(f"\n{'=' * 60}")
    print(f"Subject {subject:02d} | train={len(X_train)} val={len(X_val)} test={len(X_test)}")
    print(f"{'=' * 60}")

    for epoch in range(args.epochs):
        model.train()
        if args.augment:
            aug_x, aug_y = interaug(
                X_train,
                y_train,
                n_classes=cfg["n_classes"],
                n_aug=args.n_aug,
                n_seg=args.n_seg,
                batch_size=args.batch_size,
            )
            epoch_x = np.concatenate([X_train, aug_x])
            epoch_y = np.concatenate([y_train, aug_y])
        else:
            epoch_x = X_train
            epoch_y = y_train

        train_loader = _make_loader(
            epoch_x,
            epoch_y,
            batch_size=args.batch_size,
            shuffle=True,
            pin_memory=device.type == "cuda",
        )

        train_loss = 0.0
        train_correct = 0
        train_total = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            _, logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * x.size(0)
            train_correct += (logits.argmax(1) == y).sum().item()
            train_total += x.size(0)

        train_loss /= max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)
        val_loss, val_acc = _eval_loss_acc(model, val_loader, criterion, device)
        if args.scheduler == "plateau" and scheduler is not None:
            scheduler.step(val_loss)
        elif args.scheduler == "cosine" and scheduler is not None:
            scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        improved = val_loss < best_val_loss - args.min_delta
        if improved:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if (epoch + 1) % args.log_every == 0 or improved or epoch == 0:
            marker = " *" if improved else ""
            print(
                f"  S{subject:02d} Ep {epoch+1:4d}/{args.epochs} | "
                f"train loss={train_loss:.4f} acc={train_acc:.4f} | "
                f"val loss={val_loss:.4f} acc={val_acc:.4f} | "
                f"best={best_epoch}({best_val_acc:.4f}){marker}"
            )

        if args.patience > 0 and no_improve >= args.patience:
            print(
                f"  S{subject:02d} early stop at epoch {epoch+1} "
                f"(best epoch {best_epoch}, val_acc={best_val_acc:.4f})"
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        model = model.to(device)

    y_pred = _predict(model, test_loader, device)
    acc, prec, rec, f1, kappa = calMetrics(y_test, y_pred)
    elapsed = time.time() - start

    result = {
        "subject": subject,
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "kappa": float(kappa),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "best_val_acc": float(best_val_acc),
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "test_samples": int(len(y_test)),
        "elapsed_sec": float(elapsed),
    }

    out_dir = args.output_dir / f"subject_{subject:02d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model, out_dir / "model.pth")
    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    with open(out_dir / "metrics.json", "w") as f:
        report = classification_report(
            y_test,
            y_pred,
            target_names=cfg["class_names"],
            output_dict=True,
            zero_division=0,
        )
        json.dump({"metrics": result, "report": report}, f, indent=2)

    _plot_confusion(y_test, y_pred, cfg["class_names"], out_dir / "confusion_matrix.png", acc, kappa)

    print(
        f"  S{subject:02d} test: acc={acc*100:.2f}% "
        f"f1={f1*100:.2f}% kappa={kappa:.4f} time={elapsed:.1f}s"
    )
    return result


def _plot_confusion(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    path: Path,
    acc: float,
    kappa: float,
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    fig.colorbar(im, ax=ax, label="%")
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            color = "white" if cm_pct[i, j] > 50 else "black"
            ax.text(j, i, f"{cm_pct[i,j]:.1f}%\n({cm[i,j]})", ha="center", va="center", color=color)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"ATCNet IV-2a | acc={acc:.2%}, kappa={kappa:.4f}")
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def _save_summary(results: list[dict], args) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    accs = np.array([r["accuracy"] for r in results], dtype=float)
    kappas = np.array([r["kappa"] for r in results], dtype=float)
    summary = {
        "dataset": args.dataset,
        "protocol": "subject-dependent",
        "subjects": [r["subject"] for r in results],
        "mean_accuracy": float(accs.mean()),
        "std_accuracy": float(accs.std()),
        "mean_kappa": float(kappas.mean()),
        "std_kappa": float(kappas.std()),
        "results": results,
        "config": {
            "source": args.source,
            "mat_dir": str(args.mat_dir),
            "gdf_dir": str(args.gdf_dir),
            "label_dir": str(args.label_dir),
            "crop_start_sec": args.crop_start_sec,
            "target_samples": args.target_samples,
            "standardization": args.standardization,
            "shuffle_loaded": args.shuffle_loaded,
            "val_stratify": args.val_stratify,
            "epochs": args.epochs,
            "patience": args.patience,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "min_lr": args.min_lr,
            "optimizer": args.optimizer,
            "scheduler": args.scheduler,
            "weight_decay": args.weight_decay,
            "val_ratio": args.val_ratio,
            "augment": args.augment,
            "n_aug": args.n_aug,
            "n_seg": args.n_seg,
            "f1": args.f1,
            "D": args.D,
            "kernel_size": args.kernel_size,
            "pool_size1": args.pool_size1,
            "pool_size": args.pool_size,
            "n_windows": args.n_windows,
            "attention": args.attention,
            "fuse": args.fuse,
            "tcn_filters": args.tcn_filters,
            "tcn_depth": args.tcn_depth,
            "dropout": args.dropout,
        },
    }
    with open(args.output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    fig, ax = plt.subplots(figsize=(10, 5))
    subjects = [r["subject"] for r in results]
    ax.bar(range(len(subjects)), accs * 100, color="steelblue", alpha=0.85)
    ax.axhline(25 if args.dataset == "A" else 50, color="gray", linestyle=":", label="Chance")
    ax.axhline(accs.mean() * 100, color="red", linestyle="--", label=f"Mean {accs.mean()*100:.2f}%")
    ax.set_xticks(range(len(subjects)))
    ax.set_xticklabels([f"S{s}" for s in subjects])
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"ATCNet {DATASET_CONFIGS[args.dataset]['name']} subject-dependent")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.output_dir / "accuracy_summary.png", dpi=160, bbox_inches="tight")
    plt.close()

    print("\n" + "=" * 60)
    print("Subject-dependent summary")
    print(f"  Accuracy: {accs.mean()*100:.2f}% +/- {accs.std()*100:.2f}%")
    print(f"  Kappa:    {kappas.mean():.4f} +/- {kappas.std():.4f}")
    print("=" * 60)


def parse_args(argv: Sequence[str] | None = None):
    p = argparse.ArgumentParser(
        description="Train ATCNet on BCI Competition IV subject-dependent splits",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--source", choices=["gdf", "mat"], default="gdf")
    p.add_argument(
        "--data-dir",
        "--mat-dir",
        dest="mat_dir",
        type=Path,
        default=Path("08_Old_CTNet_Leftovers/CTNet/mymat_raw"),
        help="Directory containing legacy pre-epoched .mat files when --source mat is used.",
    )
    p.add_argument("--gdf-dir", type=Path, default=Path("06_Data/BCICIV_2a_gdf"))
    p.add_argument("--label-dir", type=Path, default=Path("06_Data/true_labels"))
    p.add_argument("--crop-start-sec", type=float, default=1.5)
    p.add_argument("--dataset", choices=["A", "B"], default="A")
    p.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 10)))
    p.add_argument("--target-samples", type=int, default=1125)

    g = p.add_argument_group("Model architecture")
    g.add_argument("--f1", type=int, default=16)
    g.add_argument("--D", type=int, default=2)
    g.add_argument("--kernel-size", type=int, default=64)
    g.add_argument("--pool-size1", type=int, default=8)
    g.add_argument("--pool-size", type=int, default=7)
    g.add_argument("--n-windows", type=int, default=5)
    g.add_argument("--attention", choices=["mha", "mhla", "se", "cbam", "none"], default="mha")
    g.add_argument("--fuse", choices=["average", "concat"], default="average")
    g.add_argument("--att-heads", type=int, default=2)
    g.add_argument("--tcn-filters", type=int, default=32)
    g.add_argument("--tcn-depth", type=int, default=2)
    g.add_argument("--tcn-kernel-size", type=int, default=4)
    g.add_argument("--dropout", type=float, default=0.3)

    g = p.add_argument_group("Training")
    g.add_argument("--epochs", type=int, default=500)
    g.add_argument("--batch-size", type=int, default=64)
    g.add_argument("--lr", type=float, default=0.001)
    g.add_argument("--min-lr", type=float, default=0.0001)
    g.add_argument("--optimizer", choices=["adam", "adamw"], default="adam")
    g.add_argument("--weight-decay", type=float, default=0.0)
    g.add_argument("--patience", type=int, default=0, help="Early-stop patience; 0 disables early stopping.")
    g.add_argument("--min-delta", type=float, default=1e-4)
    g.add_argument("--val-ratio", type=float, default=0.2)
    g.add_argument("--val-stratify", action="store_true")
    g.add_argument("--standardization", choices=["official", "global"], default="official")
    g.add_argument("--shuffle-loaded", action="store_true", default=True)
    g.add_argument("--no-shuffle-loaded", dest="shuffle_loaded", action="store_false")
    g.add_argument("--scheduler", choices=["plateau", "cosine", "none"], default="plateau")
    g.add_argument("--plateau-factor", type=float, default=0.90)
    g.add_argument("--plateau-patience", type=int, default=20)
    g.add_argument("--scheduler-t0", type=int, default=50)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--augment", action="store_true", default=False)
    g.add_argument("--no-augment", dest="augment", action="store_false")
    g.add_argument("--n-aug", type=int, default=2)
    g.add_argument("--n-seg", type=int, default=8)
    g.add_argument("--log-every", type=int, default=25)
    g.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")

    g = p.add_argument_group("Output")
    g.add_argument("--output-dir", type=Path, default=Path("03_Experiments/bci_iv2a_atcnet_official_gdf"))
    return p.parse_args(argv)


def _resolve_device(args) -> torch.device:
    if args.device == "cpu":
        return torch.device("cpu")
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested with --device cuda, but torch.cuda.is_available() is false")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True
    device = _resolve_device(args)

    cfg = DATASET_CONFIGS[args.dataset]
    data_desc = args.gdf_dir if args.source == "gdf" else args.mat_dir
    print("=" * 60)
    print(f"ATCNet {cfg['name']} subject-dependent")
    print("=" * 60)
    print(f"  Source:   {args.source}")
    print(f"  Data:     {data_desc}")
    print(f"  Subjects: {args.subjects}")
    print(f"  Device:   {device}")
    print(f"  Epochs:   {args.epochs}, patience={args.patience}")
    print(f"  Batch:    {args.batch_size}, lr={args.lr}, scheduler={args.scheduler}")
    print(f"  Output:   {args.output_dir}")
    print("=" * 60)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    results = [train_one_subject(subject, args, device) for subject in args.subjects]
    _save_summary(results, args)
    total = time.time() - t0
    print(f"\nTotal time: {datetime.timedelta(seconds=int(total))}")


if __name__ == "__main__":
    main()
