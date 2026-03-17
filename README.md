# ML Pipeline for Inverse Design of Phononic Metamaterial Lattices

A Physics-Informed Tandem Network (PITN) for predicting optimal lattice structures from target band gap frequencies.

## Overview

This pipeline solves the **inverse design problem**: given a desired phononic band gap (lower and upper frequency boundaries), predict the 43-bit binary lattice structure (exactly 10 active edges) that produces it.

**Architecture:**
| Component | Input | Output | Parameters |
|-----------|-------|--------|------------|
| Forward Model (Phase 1) | 43-bit binary structure | (lower_freq, upper_freq) | ~118K |
| Inverse Model (Phase 3) | (lower_freq, upper_freq) | 43-bit binary structure | ~135K |

The forward model serves as a differentiable physics surrogate. The inverse model uses it as a frozen verifier during training (tandem network architecture).

## Setup

### 1. Install dependencies

```bash
pip install torch scikit-learn xgboost numpy pandas matplotlib seaborn scipy joblib --break-system-packages
```

### 2. Verify dataset

Ensure these files exist in `dataset/`:
- `BinaryCode_backup.csv` — 5000 x 43 binary edge codes
- `BandGapTable_backup.csv` — 5000 x 2 band gap frequencies (kHz)

## Training

### Step 1: Train Forward Model (Phase 1)

```bash
cd /home/pratham/pratham/lbp/github/metamaterial_lattices_lbp
python scripts/run_phase1.py
```

This will:
- Train the ForwardNet (MLP: 43→256→256→128→64→2) with early stopping
- Train an XGBoost baseline for comparison
- Save the best model to `outputs/checkpoints/forward_best.pt`
- Save training curves and scatter plots to `outputs/figures/`
- Print test metrics (R², MAE, RMSE, Spearman correlation)

**Expected metrics:** R² > 0.65, MAE < 1.0 kHz

### Step 2: Train Inverse Model (Phase 3)

```bash
python scripts/run_phase3.py
```

This will:
- Load the frozen forward model from Step 1
- Train the InverseNet (MLP: 2→128→256→256→128→43) with:
  - Temperature-annealed sigmoid (2.0 → 0.5)
  - Top-K(k=10) constraint at inference for guaranteed structural validity
  - 4-term composite loss (BCE + forward verification + cardinality + entropy)
- Save the best model to `outputs/checkpoints/inverse_best.pt`
- Print test metrics (structural validity, round-trip MAE, Jaccard, novelty rate)

**Expected metrics:** 100% structural validity, round-trip R² > 0.75

## Inference

### Single target prediction

```bash
python scripts/infer.py --lower-freq 10.5 --upper-freq 14.2
```

Generates 50 candidate structures, ranks them by forward model error, and shows the top 5 with their active edge positions and predicted band gaps.

### Custom candidate count

```bash
python scripts/infer.py --lower-freq 10.5 --upper-freq 14.2 --n-candidates 100
```

### Test set evaluation

```bash
python scripts/infer.py --test
```

Runs inference on all 1500 test samples and reports aggregate metrics.

## Output Files

```
outputs/
├── checkpoints/
│   ├── forward_best.pt          # Trained forward model
│   ├── inverse_best.pt          # Trained inverse model
│   └── scaler.pkl               # Fitted StandardScaler for frequency normalization
├── logs/
│   ├── forward_training.csv     # Per-epoch training log
│   ├── inverse_training.csv     # Per-epoch training log with loss components
│   ├── phase1_test_metrics.txt  # Forward model test results
│   ├── phase1_comparison.txt    # ForwardNet vs XGBoost comparison
│   └── phase3_test_metrics.txt  # Inverse model test results
└── figures/
    ├── forward_train_curve.png  # Loss and LR curves
    ├── forward_pred_scatter.png # True vs predicted frequencies
    ├── inverse_train_curve.png  # Loss curves
    └── inverse_roundtrip.png    # Target vs reconstructed frequencies
```

## Data Split

| Split | Samples | Usage |
|-------|---------|-------|
| Train | 3000 | Model training |
| Validation | 500 | Early stopping & hyperparameter monitoring |
| Test | 1500 | Final evaluation |

Stratified on band gap width decile bins to ensure proportional representation of all frequency ranges.

## Key Design Decisions

- **SiLU activation**: Smoother gradients than ReLU/LeakyReLU for physics-informed learning
- **Top-K constraint**: Guarantees exactly 10 active edges at inference (100% structural validity)
- **Temperature annealing**: Starts soft (T=2.0) for exploration, ends sharp (T=0.5) for decisive outputs
- **Inverse-frequency sample weighting**: Addresses the right-skewed band gap width distribution (most designs have narrow gaps)
- **Frozen forward model in tandem**: Provides gradient signal for frequency consistency without catastrophic forgetting