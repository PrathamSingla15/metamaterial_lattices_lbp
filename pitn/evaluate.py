"""Evaluation metrics for forward and inverse models."""

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from pitn.config import K_ONES, WIDE_GAP_THRESHOLD


@torch.no_grad()
def evaluate_forward(model, loader, scaler, device):
    """Evaluate forward model on a DataLoader.

    Returns dict of metrics and (y_true_raw, y_pred_raw) arrays.
    """
    model.eval()
    all_pred_scaled = []
    all_true_raw = []

    for X_bits, y_scaled, y_raw in loader:
        X_bits = X_bits.to(device)
        pred = model(X_bits).cpu().numpy()
        all_pred_scaled.append(pred)
        all_true_raw.append(y_raw.numpy())

    pred_scaled = np.concatenate(all_pred_scaled)
    true_raw = np.concatenate(all_true_raw)

    # Inverse transform to original kHz scale
    pred_raw = scaler.inverse_transform(pred_scaled)

    # Core metrics
    r2_lower = r2_score(true_raw[:, 0], pred_raw[:, 0])
    r2_upper = r2_score(true_raw[:, 1], pred_raw[:, 1])
    r2_joint = r2_score(true_raw, pred_raw)

    mae_lower = mean_absolute_error(true_raw[:, 0], pred_raw[:, 0])
    mae_upper = mean_absolute_error(true_raw[:, 1], pred_raw[:, 1])
    mae_overall = mean_absolute_error(true_raw, pred_raw)

    rmse_lower = np.sqrt(mean_squared_error(true_raw[:, 0], pred_raw[:, 0]))
    rmse_upper = np.sqrt(mean_squared_error(true_raw[:, 1], pred_raw[:, 1]))
    rmse_overall = np.sqrt(mean_squared_error(true_raw, pred_raw))

    # Wide-gap performance
    widths = true_raw[:, 1] - true_raw[:, 0]
    wide_mask = widths > WIDE_GAP_THRESHOLD
    mae_wide = mean_absolute_error(true_raw[wide_mask], pred_raw[wide_mask]) if wide_mask.sum() > 0 else float("nan")

    # Spearman correlation
    rho_lower, _ = spearmanr(true_raw[:, 0], pred_raw[:, 0])
    rho_upper, _ = spearmanr(true_raw[:, 1], pred_raw[:, 1])

    metrics = {
        "R2_lower": r2_lower,
        "R2_upper": r2_upper,
        "R2_joint": r2_joint,
        "MAE_lower_kHz": mae_lower,
        "MAE_upper_kHz": mae_upper,
        "MAE_overall_kHz": mae_overall,
        "RMSE_lower_kHz": rmse_lower,
        "RMSE_upper_kHz": rmse_upper,
        "RMSE_overall_kHz": rmse_overall,
        "MAE_wide_gap_kHz": mae_wide,
        "Spearman_lower": rho_lower,
        "Spearman_upper": rho_upper,
    }
    return metrics, true_raw, pred_raw


@torch.no_grad()
def evaluate_inverse(inv_model, fwd_model, loader, scaler, device,
                     train_codes=None):
    """Evaluate inverse model on a DataLoader.

    Args:
        inv_model: trained InverseNet
        fwd_model: trained ForwardNet (for round-trip)
        loader: test DataLoader
        scaler: fitted StandardScaler
        device: torch device
        train_codes: set of tuples of training binary codes (for novelty check)

    Returns dict of metrics.
    """
    inv_model.eval()
    fwd_model.eval()

    all_pred_bits = []
    all_true_bits = []
    all_target_raw = []
    all_recon_raw = []

    for X_bits, y_scaled, y_raw in loader:
        y_scaled = y_scaled.to(device)
        X_bits_np = X_bits.numpy()

        # Inverse model: freq -> structure (hard binary via top-K)
        pred_bits = inv_model.predict(y_scaled).cpu().numpy()

        # Round-trip: predicted structure -> forward model -> reconstructed freq
        pred_bits_tensor = torch.tensor(pred_bits, dtype=torch.float32).to(device)
        recon_freq_scaled = fwd_model(pred_bits_tensor).cpu().numpy()
        recon_freq_raw = scaler.inverse_transform(recon_freq_scaled)

        all_pred_bits.append(pred_bits)
        all_true_bits.append(X_bits_np)
        all_target_raw.append(y_raw.numpy())
        all_recon_raw.append(recon_freq_raw)

    pred_bits = np.concatenate(all_pred_bits)
    true_bits = np.concatenate(all_true_bits)
    target_raw = np.concatenate(all_target_raw)
    recon_raw = np.concatenate(all_recon_raw)

    n_samples = len(pred_bits)

    # 1. Structural validity: exactly K_ONES active edges
    edge_counts = pred_bits.sum(axis=1)
    validity = (edge_counts == K_ONES).mean() * 100

    # 2. Round-trip band gap error
    rt_mae_lower = mean_absolute_error(target_raw[:, 0], recon_raw[:, 0])
    rt_mae_upper = mean_absolute_error(target_raw[:, 1], recon_raw[:, 1])
    rt_mae = mean_absolute_error(target_raw, recon_raw)
    rt_r2 = r2_score(target_raw, recon_raw)

    # 3. Bit-level accuracy
    bit_accuracy = (pred_bits == true_bits).mean() * 100

    # 4. Jaccard similarity (per sample, then average)
    intersection = (pred_bits * true_bits).sum(axis=1)
    union = ((pred_bits + true_bits) > 0).sum(axis=1)
    jaccard = np.where(union > 0, intersection / union, 0.0)
    jaccard_mean = jaccard.mean()

    # 5. Novelty rate
    novelty_rate = 0.0
    if train_codes is not None:
        novel = sum(
            1 for row in pred_bits
            if tuple(row.astype(int)) not in train_codes
        )
        novelty_rate = novel / n_samples * 100

    metrics = {
        "Structural_Validity_%": validity,
        "RoundTrip_MAE_lower_kHz": rt_mae_lower,
        "RoundTrip_MAE_upper_kHz": rt_mae_upper,
        "RoundTrip_MAE_overall_kHz": rt_mae,
        "RoundTrip_R2": rt_r2,
        "Bit_Accuracy_%": bit_accuracy,
        "Jaccard_Similarity": jaccard_mean,
        "Novelty_Rate_%": novelty_rate,
    }
    return metrics, target_raw, recon_raw, pred_bits
