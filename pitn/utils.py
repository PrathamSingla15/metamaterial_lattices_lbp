"""Utility functions: seeding, checkpointing, plotting."""

import random
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pitn.config import CHECKPOINT_DIR, LOG_DIR, FIG_DIR, OUTPUT_DIR


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        dev = torch.device("cpu")
        print("Using CPU")
    return dev


def make_output_dirs() -> None:
    for d in [CHECKPOINT_DIR, LOG_DIR, FIG_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def save_checkpoint(state: dict, path) -> None:
    torch.save(state, path)


def load_checkpoint(path, model, optimizer=None):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt


def get_loss_weights(epoch: int, schedule: list) -> tuple:
    """Return (lambda_fwd, mu_card, gamma_entropy) for the given epoch."""
    for start, end, lam, mu, gamma in schedule:
        if start <= epoch < end:
            return lam, mu, gamma
    # If past all scheduled ranges, use the last one
    return schedule[-1][2], schedule[-1][3], schedule[-1][4]


def get_temperature(epoch: int, temp_start: float, temp_end: float,
                    anneal_epochs: int) -> float:
    """Linear temperature annealing."""
    if epoch >= anneal_epochs:
        return temp_end
    return temp_start - (temp_start - temp_end) * epoch / anneal_epochs


def plot_training_curves(log_path, save_path, title="Training Curves"):
    """Plot train/val loss from a CSV log file."""
    import pandas as pd
    df = pd.read_csv(log_path)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(df["epoch"], df["train_loss"], label="Train")
    axes[0].plot(df["epoch"], df["val_loss"], label="Val")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title(f"{title} - Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    if "lr" in df.columns:
        axes[1].plot(df["epoch"], df["lr"])
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Learning Rate")
        axes[1].set_title("Learning Rate Schedule")
        axes[1].grid(True, alpha=0.3)
    elif "val_r2" in df.columns:
        axes[1].plot(df["epoch"], df["val_r2"])
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Val R²")
        axes[1].set_title("Validation R²")
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_prediction_scatter(y_true, y_pred, labels, save_path):
    """Scatter plot of true vs predicted values."""
    n = len(labels)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, i, label in zip(axes, range(n), labels):
        ax.scatter(y_true[:, i], y_pred[:, i], alpha=0.3, s=10)
        lo = min(y_true[:, i].min(), y_pred[:, i].min())
        hi = max(y_true[:, i].max(), y_pred[:, i].max())
        ax.plot([lo, hi], [lo, hi], "r--", lw=1)
        ax.set_xlabel(f"True {label}")
        ax.set_ylabel(f"Predicted {label}")
        ax.set_title(label)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
