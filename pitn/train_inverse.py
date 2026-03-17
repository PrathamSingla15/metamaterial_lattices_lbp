"""Phase 3: Inverse model training loop."""

import csv
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from pitn.config import (
    INV_LR, INV_WD, INV_EPOCHS, INV_PATIENCE, INV_TMAX,
    INV_TEMP_START, INV_TEMP_END, INV_TEMP_ANNEAL_EPOCHS,
    INV_LOSS_SCHEDULE, CHECKPOINT_DIR, LOG_DIR, FIG_DIR,
)
from pitn.models import ForwardNet, InverseNet
from pitn.losses import inverse_loss
from pitn.evaluate import evaluate_inverse
from pitn.utils import (
    save_checkpoint, load_checkpoint, get_loss_weights, get_temperature,
    plot_training_curves, plot_prediction_scatter,
)


def train_inverse(train_loader, val_loader, test_loader, scaler, device,
                  fwd_ckpt_path=None):
    """Train the inverse model end-to-end.

    Args:
        fwd_ckpt_path: path to trained forward model checkpoint

    Returns path to best inverse checkpoint.
    """
    if fwd_ckpt_path is None:
        fwd_ckpt_path = CHECKPOINT_DIR / "forward_best.pt"

    # Load and freeze forward model
    fwd_model = ForwardNet().to(device)
    load_checkpoint(fwd_ckpt_path, fwd_model)
    fwd_model.eval()
    fwd_model.requires_grad_(False)
    print("Forward model loaded and frozen.")

    # Inverse model
    inv_model = InverseNet().to(device)
    optimizer = AdamW(inv_model.parameters(), lr=INV_LR, weight_decay=INV_WD)
    scheduler = CosineAnnealingLR(optimizer, T_max=INV_TMAX)

    n_params = sum(p.numel() for p in inv_model.parameters())
    print(f"InverseNet parameters: {n_params:,}")

    best_val_loss = float("inf")
    patience_counter = 0
    ckpt_path = CHECKPOINT_DIR / "inverse_best.pt"
    log_path = LOG_DIR / "inverse_training.csv"

    log_file = open(log_path, "w", newline="")
    fields = ["epoch", "temp", "lambda", "mu", "gamma",
              "train_loss", "val_loss", "val_L_bce", "val_L_fwd",
              "val_L_card", "val_L_entropy", "lr"]
    writer = csv.DictWriter(log_file, fieldnames=fields)
    writer.writeheader()

    for epoch in range(INV_EPOCHS):
        temp = get_temperature(epoch, INV_TEMP_START, INV_TEMP_END,
                               INV_TEMP_ANNEAL_EPOCHS)
        lam, mu, gamma = get_loss_weights(epoch, INV_LOSS_SCHEDULE)

        # ── Train ──
        inv_model.train()
        train_losses = []
        for X_bits, y_scaled, _ in train_loader:
            X_bits, y_scaled = X_bits.to(device), y_scaled.to(device)

            optimizer.zero_grad()
            p_soft = inv_model(y_scaled, temperature=temp)
            loss, _ = inverse_loss(p_soft, X_bits, y_scaled, fwd_model,
                                   lam, mu, gamma)
            loss.backward()
            nn.utils.clip_grad_norm_(inv_model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        avg_train = sum(train_losses) / len(train_losses)
        scheduler.step()

        # ── Validate ──
        inv_model.eval()
        val_components = {"L_bce": [], "L_fwd": [], "L_card": [], "L_entropy": [],
                          "total": []}
        with torch.no_grad():
            for X_bits, y_scaled, _ in val_loader:
                X_bits, y_scaled = X_bits.to(device), y_scaled.to(device)
                p_soft = inv_model(y_scaled, temperature=1.0)
                _, comps = inverse_loss(p_soft, X_bits, y_scaled, fwd_model,
                                        lam, mu, gamma)
                for k, v in comps.items():
                    val_components[k].append(v)

        avg_val = np.mean(val_components["total"])
        avg_comps = {k: np.mean(v) for k, v in val_components.items()}

        current_lr = optimizer.param_groups[0]["lr"]
        writer.writerow({
            "epoch": epoch,
            "temp": f"{temp:.3f}",
            "lambda": f"{lam:.2f}",
            "mu": f"{mu:.2f}",
            "gamma": f"{gamma:.3f}",
            "train_loss": f"{avg_train:.6f}",
            "val_loss": f"{avg_val:.6f}",
            "val_L_bce": f"{avg_comps['L_bce']:.6f}",
            "val_L_fwd": f"{avg_comps['L_fwd']:.6f}",
            "val_L_card": f"{avg_comps['L_card']:.6f}",
            "val_L_entropy": f"{avg_comps['L_entropy']:.6f}",
            "lr": f"{current_lr:.6f}",
        })
        log_file.flush()

        # Monitor: BCE + lambda * L_fwd (primary objectives)
        monitor = avg_comps["L_bce"] + lam * avg_comps["L_fwd"]

        if monitor < best_val_loss:
            best_val_loss = monitor
            patience_counter = 0
            save_checkpoint({
                "epoch": epoch,
                "model_state_dict": inv_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": avg_val,
                "monitor": monitor,
            }, ckpt_path)
        else:
            patience_counter += 1

        if epoch % 20 == 0 or patience_counter == 0:
            print(f"  Epoch {epoch:3d} | T={temp:.2f} train={avg_train:.4f} "
                  f"val={avg_val:.4f} BCE={avg_comps['L_bce']:.4f} "
                  f"Fwd={avg_comps['L_fwd']:.4f} Card={avg_comps['L_card']:.4f} "
                  f"lr={current_lr:.6f} pat={patience_counter}/{INV_PATIENCE}")

        if patience_counter >= INV_PATIENCE:
            print(f"  Early stopping at epoch {epoch}")
            break

    log_file.close()

    # ── Final evaluation on test set ──
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    inv_model.load_state_dict(ckpt["model_state_dict"])
    print(f"\nBest inverse model from epoch {ckpt['epoch']} "
          f"(val_loss={ckpt['val_loss']:.4f})")

    # Build training code set for novelty check
    train_codes = set()
    for X_bits, _, _ in train_loader:
        for row in X_bits.numpy():
            train_codes.add(tuple(row.astype(int)))

    test_metrics, target_raw, recon_raw, pred_bits = evaluate_inverse(
        inv_model, fwd_model, test_loader, scaler, device, train_codes
    )

    print("\n── Inverse Model Test Metrics ──")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")

    # Save metrics
    with open(LOG_DIR / "phase3_test_metrics.txt", "w") as f:
        f.write("Inverse Model (InverseNet) Test Metrics\n")
        f.write("=" * 45 + "\n")
        for k, v in test_metrics.items():
            f.write(f"{k}: {v:.4f}\n")

    # Plots
    plot_training_curves(log_path, FIG_DIR / "inverse_train_curve.png",
                         title="Inverse Model")
    plot_prediction_scatter(target_raw, recon_raw,
                            ["Lower Freq (kHz)", "Upper Freq (kHz)"],
                            FIG_DIR / "inverse_roundtrip.png")

    return ckpt_path, test_metrics
