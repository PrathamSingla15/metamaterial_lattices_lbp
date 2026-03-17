"""Data loading, preprocessing, splitting, and DataLoader construction."""

import numpy as np
import pandas as pd
import joblib
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from pitn.config import (
    BINARY_CSV, BANDGAP_CSV, CHECKPOINT_DIR,
    RANDOM_SEED, N_TRAIN_TOTAL, N_TEST, N_VAL, N_TRAIN,
    N_WIDTH_BINS, FWD_BATCH, INV_BATCH,
)


class PhononDataset(Dataset):
    """Dataset returning (binary_code, freq_scaled, freq_raw)."""

    def __init__(self, X_bits, y_freq_scaled, y_freq_raw):
        self.X = torch.tensor(X_bits, dtype=torch.float32)
        self.y_scaled = torch.tensor(y_freq_scaled, dtype=torch.float32)
        self.y_raw = torch.tensor(y_freq_raw, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y_scaled[idx], self.y_raw[idx]


def load_raw_data():
    """Load CSVs and return numpy arrays."""
    X = pd.read_csv(BINARY_CSV, header=None, sep=r"\s+").values.astype(np.float32)
    y = pd.read_csv(BANDGAP_CSV, header=None, sep=r"\s+").values.astype(np.float32)
    return X, y


def compute_width_bins(y, n_bins=N_WIDTH_BINS):
    """Compute band gap width and bin indices for stratification."""
    widths = y[:, 1] - y[:, 0]  # upper - lower
    # Use qcut for decile bins; handle edge cases with duplicates='drop'
    bins = pd.qcut(widths, q=n_bins, labels=False, duplicates="drop")
    return widths, bins


def stratified_split(X, y, seed=RANDOM_SEED):
    """Split data into train/val/test with stratification on width bins.

    Returns (X_train, y_train), (X_val, y_val), (X_test, y_test)
    """
    widths, bins = compute_width_bins(y)

    # First split: train+val (3500) vs test (1500)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=N_TEST, random_state=seed)
    trainval_idx, test_idx = next(sss1.split(X, bins))

    # Second split: train (3000) vs val (500) from the 3500
    bins_trainval = bins[trainval_idx]
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=N_VAL, random_state=seed)
    train_rel_idx, val_rel_idx = next(sss2.split(X[trainval_idx], bins_trainval))
    train_idx = trainval_idx[train_rel_idx]
    val_idx = trainval_idx[val_rel_idx]

    return (
        (X[train_idx], y[train_idx]),
        (X[val_idx], y[val_idx]),
        (X[test_idx], y[test_idx]),
    )


def compute_sample_weights(y_train):
    """Inverse-frequency weights based on band gap width bins."""
    widths = y_train[:, 1] - y_train[:, 0]
    # Log1p transform for better binning of skewed distribution
    widths_log = np.log1p(widths)
    bins = pd.qcut(widths_log, q=N_WIDTH_BINS, labels=False, duplicates="drop")
    bin_counts = np.bincount(bins)
    bin_weights = 1.0 / (bin_counts + 1)
    bin_weights = bin_weights / bin_weights.sum() * len(bin_weights)
    sample_weights = bin_weights[bins]
    return sample_weights


def build_dataloaders(save_scaler=True):
    """Build train/val/test DataLoaders with preprocessing.

    Returns:
        train_loader, val_loader, test_loader, scaler
    """
    X, y = load_raw_data()

    # Stratified split
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = stratified_split(X, y)

    print(f"Split sizes: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

    # Fit scaler on training frequencies only
    scaler = StandardScaler()
    y_train_scaled = scaler.fit_transform(y_train)
    y_val_scaled = scaler.transform(y_val)
    y_test_scaled = scaler.transform(y_test)

    if save_scaler:
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, CHECKPOINT_DIR / "scaler.pkl")
        print(f"Scaler saved to {CHECKPOINT_DIR / 'scaler.pkl'}")

    # Datasets
    train_ds = PhononDataset(X_train, y_train_scaled, y_train)
    val_ds = PhononDataset(X_val, y_val_scaled, y_val)
    test_ds = PhononDataset(X_test, y_test_scaled, y_test)

    # Weighted sampler for training
    sample_weights = compute_sample_weights(y_train)
    sampler = WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.float64),
        num_samples=len(train_ds),
        replacement=True,
    )

    train_loader = DataLoader(train_ds, batch_size=FWD_BATCH, sampler=sampler,
                              num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=FWD_BATCH, shuffle=False,
                            num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=FWD_BATCH, shuffle=False,
                             num_workers=0)

    return train_loader, val_loader, test_loader, scaler


def build_inverse_dataloaders():
    """Build DataLoaders for inverse model training (smaller batch size).

    Returns:
        train_loader, val_loader, test_loader, scaler
    """
    X, y = load_raw_data()
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = stratified_split(X, y)

    # Load the scaler fitted during forward model training
    scaler = joblib.load(CHECKPOINT_DIR / "scaler.pkl")
    y_train_scaled = scaler.transform(y_train)
    y_val_scaled = scaler.transform(y_val)
    y_test_scaled = scaler.transform(y_test)

    train_ds = PhononDataset(X_train, y_train_scaled, y_train)
    val_ds = PhononDataset(X_val, y_val_scaled, y_val)
    test_ds = PhononDataset(X_test, y_test_scaled, y_test)

    sample_weights = compute_sample_weights(y_train)
    sampler = WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.float64),
        num_samples=len(train_ds),
        replacement=True,
    )

    train_loader = DataLoader(train_ds, batch_size=INV_BATCH, sampler=sampler,
                              num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=INV_BATCH, shuffle=False,
                            num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=INV_BATCH, shuffle=False,
                             num_workers=0)

    return train_loader, val_loader, test_loader, scaler
