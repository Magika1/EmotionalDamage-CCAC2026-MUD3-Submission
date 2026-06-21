import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: dict):
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def append_metrics_csv(path: Path, row: dict):
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def plot_metrics_curves(metrics_csv_path: Path, output_path: Path):
    if not metrics_csv_path.exists():
        return

    epochs = []
    train_loss, val_loss = [], []
    train_f1, val_f1 = [], []
    train_acc, val_acc = [], []

    with metrics_csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row["epoch"]))
            train_loss.append(float(row["train_loss"]))
            val_loss.append(float(row["val_loss"]))
            train_f1.append(float(row["train_f1"]))
            val_f1.append(float(row["val_f1"]))
            train_acc.append(float(row.get("train_acc", 0.0)))
            val_acc.append(float(row.get("val_acc", 0.0)))

    if not epochs:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(epochs, train_loss, label="train_loss")
    axes[0].plot(epochs, val_loss, label="val_loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_f1, label="train_f1")
    axes[1].plot(epochs, val_f1, label="val_f1")
    axes[1].set_title("F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    axes[2].plot(epochs, train_acc, label="train_acc")
    axes[2].plot(epochs, val_acc, label="val_acc")
    axes[2].set_title("Accuracy")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylim(0.0, 1.0)
    axes[2].grid(alpha=0.3)
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
