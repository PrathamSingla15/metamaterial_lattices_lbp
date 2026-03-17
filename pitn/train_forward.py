"""Phase 1: Forward model training loop."""

import csv
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

from pitn.config import (
    FWD_LR, FWD_WD, FWD_EPOCHS, FWD_PATIENCE, FWD_T0, FWD_TMULT,
    CHECKPOINT_DIR, LOG_DIR, FIG_DIR,
)
from pitn.models import ForwardNet
from pitn.losses import forward_loss
from pitn.evaluate import evaluate_forward
from pitn.utils import save_checkpoint, plot_training_curves, plot_prediction_scatter


def train_forward(train_loader, val_loader, test_loader, scaler, device):
    """Train the forward model end-to-end.

    Returns path to best checkpoint.
    """
    model = ForwardNet().to(device)
    optimizer = AdamW(model.parameters(), lr=FWD_LR, weight_decay=FWD_WD)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=FWD_T0, T_mult=FWD_TMULT)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"ForwardNet parameters: {n_params:,}")

    best_val_loss = float("inf")
    patience_counter = 0
    ckpt_path = CHECKPOINT_DIR / "forward_best.pt"
    log_path = LOG_DIR / "forward_training.csv"

    # CSV log
    log_file = open(log_path, "w", newline="")
    writer = csv.DictWriter(log_file,
                            fieldnames=["epoch", "train_loss", "val_loss", "val_r2", "lr"])
    writer.writeheader()

    for epoch in range(FWD_EPOCHS):
        # ── Train ──
        model.train()
        train_losses = []
        for batch_idx, (X, y_scaled, _) in enumerate(train_loader):
            X, y_scaled = X.to(device), y_scaled.to(device)
            optimizer.zero_grad()
            pred = model(X)
            loss = forward_loss(pred, y_scaled)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step(epoch + batch_idx / len(train_loader))
            train_losses.append(loss.item())

        avg_train = sum(train_losses) / len(train_losses)

        # ── Validate ──
        model.eval()
        val_losses = []
        with torch.no_grad():
            for X, y_scaled, _ in val_loader:
                X, y_scaled = X.to(device), y_scaled.to(device)
                pred = model(X)
                loss = forward_loss(pred, y_scaled)
                val_losses.append(loss.item())
        avg_val = sum(val_losses) / len(val_losses)

        # Quick R² on validation
        val_metrics, _, _ = evaluate_forward(model, val_loader, scaler, device)
        val_r2 = val_metrics["R2_joint"]

        current_lr = optimizer.param_groups[0]["lr"]
        writer.writerow({
            "epoch": epoch,
            "train_loss": f"{avg_train:.6f}",
            "val_loss": f"{avg_val:.6f}",
            "val_r2": f"{val_r2:.4f}",
            "lr": f"{current_lr:.6f}",
        })
        log_file.flush()

        # ── Checkpoint ──
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            patience_counter = 0
            save_checkpoint({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": avg_val,
                "val_r2": val_r2,
            }, ckpt_path)
        else:
            patience_counter += 1

        if epoch % 20 == 0 or patience_counter == 0:
            print(f"  Epoch {epoch:3d} | train={avg_train:.4f} val={avg_val:.4f} "
                  f"R²={val_r2:.4f} lr={current_lr:.6f} patience={patience_counter}/{FWD_PATIENCE}")

        if patience_counter >= FWD_PATIENCE:
            print(f"  Early stopping at epoch {epoch}")
            break

    log_file.close()

    # ── Final evaluation on test set ──
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"\nBest forward model from epoch {ckpt['epoch']} (val_loss={ckpt['val_loss']:.4f})")

    test_metrics, y_true, y_pred = evaluate_forward(model, test_loader, scaler, device)

    print("\n── Forward Model Test Metrics ──")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")

    # Save metrics
    with open(LOG_DIR / "phase1_test_metrics.txt", "w") as f:
        f.write("Forward Model (ForwardNet) Test Metrics\n")
        f.write("=" * 45 + "\n")
        for k, v in test_metrics.items():
            f.write(f"{k}: {v:.4f}\n")

    # Plots
    plot_training_curves(log_path, FIG_DIR / "forward_train_curve.png",
                         title="Forward Model")
    plot_prediction_scatter(y_true, y_pred,
                            ["Lower Freq (kHz)", "Upper Freq (kHz)"],
                            FIG_DIR / "forward_pred_scatter.png")

    return ckpt_path, test_metrics
