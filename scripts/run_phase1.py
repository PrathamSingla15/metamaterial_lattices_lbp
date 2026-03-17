"""
Phase 1: Train Forward Model + XGBoost Baseline
Usage: python scripts/run_phase1.py
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

from pitn.config import RANDOM_SEED, XGB_PARAMS, LOG_DIR
from pitn.utils import set_seed, get_device, make_output_dirs
from pitn.data import build_dataloaders
from pitn.train_forward import train_forward


def train_xgboost_baseline(train_loader, test_loader):
    """Train XGBoost baseline for comparison."""
    print("\n" + "=" * 50)
    print("Training XGBoost Baseline")
    print("=" * 50)

    # Collect all data from loaders
    X_train, y_train = [], []
    for X, _, y_raw in train_loader:
        X_train.append(X.numpy())
        y_train.append(y_raw.numpy())
    X_train = np.concatenate(X_train)
    y_train = np.concatenate(y_train)

    X_test, y_test = [], []
    for X, _, y_raw in test_loader:
        X_test.append(X.numpy())
        y_test.append(y_raw.numpy())
    X_test = np.concatenate(X_test)
    y_test = np.concatenate(y_test)

    # Train
    xgb = MultiOutputRegressor(XGBRegressor(**XGB_PARAMS))
    xgb.fit(X_train, y_train)
    y_pred = xgb.predict(X_test)

    # Metrics
    from sklearn.metrics import r2_score, mean_absolute_error
    from scipy.stats import spearmanr

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2_lower = r2_score(y_test[:, 0], y_pred[:, 0])
    r2_upper = r2_score(y_test[:, 1], y_pred[:, 1])
    mae_lower = mean_absolute_error(y_test[:, 0], y_pred[:, 0])
    mae_upper = mean_absolute_error(y_test[:, 1], y_pred[:, 1])
    rho_lower, _ = spearmanr(y_test[:, 0], y_pred[:, 0])
    rho_upper, _ = spearmanr(y_test[:, 1], y_pred[:, 1])

    metrics = {
        "R2_joint": r2,
        "R2_lower": r2_lower,
        "R2_upper": r2_upper,
        "MAE_overall_kHz": mae,
        "MAE_lower_kHz": mae_lower,
        "MAE_upper_kHz": mae_upper,
        "Spearman_lower": rho_lower,
        "Spearman_upper": rho_upper,
    }

    print("\n── XGBoost Baseline Test Metrics ──")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    return metrics


def main():
    set_seed(RANDOM_SEED)
    make_output_dirs()
    device = get_device()

    print("=" * 50)
    print("Phase 1: Forward Model Training")
    print("=" * 50)

    train_loader, val_loader, test_loader, scaler = build_dataloaders()
    ckpt_path, nn_metrics = train_forward(train_loader, val_loader, test_loader,
                                          scaler, device)
    xgb_metrics = train_xgboost_baseline(train_loader, test_loader)

    # Comparison table
    print("\n" + "=" * 60)
    print(f"{'Metric':<25} {'ForwardNet':>15} {'XGBoost':>15}")
    print("-" * 60)
    for key in ["R2_joint", "R2_lower", "R2_upper", "MAE_overall_kHz",
                "MAE_lower_kHz", "MAE_upper_kHz", "Spearman_lower", "Spearman_upper"]:
        nn_val = nn_metrics.get(key, float("nan"))
        xgb_val = xgb_metrics.get(key, float("nan"))
        print(f"  {key:<23} {nn_val:>15.4f} {xgb_val:>15.4f}")
    print("=" * 60)

    # Save comparison
    with open(LOG_DIR / "phase1_comparison.txt", "w") as f:
        f.write(f"{'Metric':<25} {'ForwardNet':>15} {'XGBoost':>15}\n")
        f.write("-" * 60 + "\n")
        for key in ["R2_joint", "R2_lower", "R2_upper", "MAE_overall_kHz",
                     "MAE_lower_kHz", "MAE_upper_kHz", "Spearman_lower", "Spearman_upper"]:
            nn_val = nn_metrics.get(key, float("nan"))
            xgb_val = xgb_metrics.get(key, float("nan"))
            f.write(f"{key:<25} {nn_val:>15.4f} {xgb_val:>15.4f}\n")

    print(f"\nForward model checkpoint: {ckpt_path}")
    print("Phase 1 complete.")


if __name__ == "__main__":
    main()
