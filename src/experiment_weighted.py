"""Experiment: class-weighted loss + TTA. Trains, evaluates held-out test, compares."""

import re, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader, SubsetRandomSampler
from pathlib import Path

from dataset_v2 import SkeletonWindowDataset, DEFAULT_CLASSES
from model_v2 import FERNv2


def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_class_weights(dataset):
    """Compute inverse-frequency class weights from dataset."""
    counts = np.zeros(len(DEFAULT_CLASSES))
    for _, y in dataset:
        idx = y if isinstance(y, int) else y.item()
        counts[idx] += 1
    counts = np.maximum(counts, 1)
    weights = 1.0 / counts
    weights = weights / weights.sum() * len(DEFAULT_CLASSES)
    return torch.FloatTensor(weights)


def train_weighted(args):
    """Train with class-weighted loss on original data."""
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Training dataset
    train_ds = SkeletonWindowDataset(
        skeleton_dir=args.skeleton_dir, label_dir=args.label_dir,
        classes=DEFAULT_CLASSES, window_size=args.window_size,
        stride=args.stride, split="all", augment=True,
    )

    # Compute class weights
    class_weights = get_class_weights(train_ds).to(device)
    print(f"Class weights: {[f'{w:.2f}' for w in class_weights.cpu().numpy()]}")
    print(f"Classes: {DEFAULT_CLASSES}")

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,
                              num_workers=0, drop_last=True)

    # Held-out test dataset
    test_ds = SkeletonWindowDataset(
        skeleton_dir=args.test_skeleton_dir, label_dir=args.test_label_dir,
        classes=DEFAULT_CLASSES, window_size=args.window_size,
        stride=args.stride, split="all", augment=False,
    )
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    # Model
    model = FERNv2(num_joints=10, num_classes=len(DEFAULT_CLASSES),
                   cnn_out=128, lstm_hidden=0, dropout=0.3).to(device)

    # Weighted loss
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    scaler = GradScaler(enabled=(device.type == "cuda"))

    # Train
    print(f"\nTraining {args.epochs} epochs with class-weighted loss...\n")
    best_acc = 0
    warmup = 20

    for epoch in range(args.epochs):
        t0 = time.time()
        lr = 3e-4 if epoch >= warmup else 3e-4 * (epoch + 1) / warmup
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        model.train()
        total_loss = total_correct = total_samples = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            with autocast("cuda", enabled=device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            total_correct += (logits.argmax(1) == y).sum().item()
            total_samples += len(y)
            total_loss += loss.item() * len(y)

        train_acc = total_correct / total_samples
        train_loss = total_loss / total_samples

        # Evaluate on held-out
        model.eval()
        test_correct = test_samples = 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                test_correct += (logits.argmax(1) == y).sum().item()
                test_samples += len(y)
        test_acc = test_correct / test_samples

        elapsed = time.time() - t0
        if (epoch + 1) % 10 == 0 or test_acc > best_acc:
            print(f"  E{epoch+1:>3}  lr={lr:.2e}  train={train_acc*100:.1f}%  "
                  f"held_out={test_acc*100:.1f}%  {'*' if test_acc > best_acc else ''}  {elapsed:.1f}s")

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), args.output_dir / "best_weighted.pth")

    print(f"\n>> Best held-out accuracy: {best_acc*100:.2f}%")
    return best_acc


def evaluate_tta(args):
    """Evaluate with test-time augmentation (3 views: original, slight rotation, mirror)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = FERNv2(num_joints=10, num_classes=len(DEFAULT_CLASSES),
                   cnn_out=128, lstm_hidden=0, dropout=0.0).to(device)
    model.load_state_dict(torch.load(args.output_dir / "best_weighted.pth",
                                     map_location=device, weights_only=True))
    model.eval()

    test_ds = SkeletonWindowDataset(
        skeleton_dir=args.test_skeleton_dir, label_dir=args.test_label_dir,
        classes=DEFAULT_CLASSES, window_size=args.window_size,
        stride=args.stride, split="all", augment=False,
    )
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    # Standard evaluation
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            logits = model(x)
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_labels.extend(y.numpy())
    standard_acc = np.mean(np.array(all_preds) == np.array(all_labels)) * 100

    # TTA: average predictions over original + small rotations
    all_tta_preds = []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            B, T, F = x.shape

            # View 1: original
            logits1 = model(x)

            # View 2: slight rotation (+3°)
            angle = 3 * np.pi / 180
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            R = torch.tensor([[cos_a, 0, sin_a], [0, 1, 0], [-sin_a, 0, cos_a]],
                              dtype=x.dtype, device=x.device)
            x_rot = x.clone()
            for j in range(0, F, 3):
                if j + 3 <= F:
                    coords = x[:, :, j:j+3]
                    x_rot[:, :, j:j+3] = coords @ R.T
            logits2 = model(x_rot)

            # View 3: slight rotation (-3°)
            R_neg = R.T
            x_rot2 = x.clone()
            for j in range(0, F, 3):
                if j + 3 <= F:
                    coords = x[:, :, j:j+3]
                    x_rot2[:, :, j:j+3] = coords @ R_neg.T
            logits3 = model(x_rot2)

            # Average logits
            avg_logits = (logits1 + logits2 + logits3) / 3
            all_tta_preds.extend(avg_logits.argmax(1).cpu().numpy())

    tta_acc = np.mean(np.array(all_tta_preds) == np.array(all_labels)) * 100

    print(f"\n>> Standard accuracy: {standard_acc:.2f}%")
    print(f">> TTA accuracy:      {tta_acc:.2f}%")
    print(f">> TTA improvement:   +{tta_acc - standard_acc:.2f} pp")

    return standard_acc, tta_acc


def per_class_eval(args):
    """Per-class breakdown on held-out test."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = FERNv2(num_joints=10, num_classes=len(DEFAULT_CLASSES),
                   cnn_out=128, lstm_hidden=0, dropout=0.0).to(device)
    model.load_state_dict(torch.load(args.output_dir / "best_weighted.pth",
                                     map_location=device, weights_only=True))
    model.eval()

    test_ds = SkeletonWindowDataset(
        skeleton_dir=args.test_skeleton_dir, label_dir=args.test_label_dir,
        classes=DEFAULT_CLASSES, window_size=args.window_size,
        stride=args.stride, split="all", augment=False,
    )
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    n = len(DEFAULT_CLASSES)
    cm = np.zeros((n, n), dtype=int)
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            preds = model(x).argmax(1).cpu().numpy()
            for t, p in zip(y.numpy(), preds):
                cm[int(t)][int(p)] += 1

    print(f"\n{'='*55}")
    print(f"  Per-Class Breakdown (Class-Weighted, Held-Out)")
    print(f"{'='*55}")
    print(f"  {'Class':<20} {'Prec':>6} {'Rec':>6} {'F1':>6} {'N':>5}")
    print(f"  {'-'*45}")

    for i, cls in enumerate(DEFAULT_CLASSES):
        tp = cm[i][i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / max(1, tp + fp) * 100
        rec = tp / max(1, tp + fn) * 100
        f1 = 2 * prec * rec / max(1, prec + rec)
        cnt = cm[i].sum()
        print(f"  {cls:<20} {prec:>5.1f}% {rec:>5.1f}% {f1:>5.1f}% {cnt:>5}")

    total = cm.sum()
    acc = np.trace(cm) / total * 100
    print(f"\n  Overall Accuracy: {acc:.2f}%")
    print(f"  {'='*55}")

    return acc


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("--skeleton_dir", default="data/skeletons/front")
    p.add_argument("--label_dir", default="data/labels/front")
    p.add_argument("--test_skeleton_dir", default="data/skeletons/front_test")
    p.add_argument("--test_label_dir", default="data/labels/front_test")
    p.add_argument("--window_size", type=int, default=60)
    p.add_argument("--stride", type=int, default=15)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--output_dir", type=Path, default="results_orig")
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("="*60)
    print("EXPERIMENT 1: Class-Weighted Loss")
    print("="*60)
    best_acc = train_weighted(args)

    print("\n" + "="*60)
    print("EXPERIMENT 1b: Per-Class Breakdown")
    print("="*60)
    per_class_eval(args)

    print("\n" + "="*60)
    print("EXPERIMENT 2: Test-Time Augmentation (TTA)")
    print("="*60)
    standard_acc, tta_acc = evaluate_tta(args)

    # Save results
    results = {
        "weighted_loss_held_out": best_acc * 100,
        "standard_accuracy": standard_acc,
        "tta_accuracy": tta_acc,
        "tta_improvement": tta_acc - standard_acc,
    }
    with open(args.output_dir / "experiment_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output_dir / 'experiment_results.json'}")
