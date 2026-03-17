"""Central configuration for all hyperparameters and paths."""

from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "dataset"
OUTPUT_DIR = ROOT / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
LOG_DIR = OUTPUT_DIR / "logs"
FIG_DIR = OUTPUT_DIR / "figures"

BINARY_CSV = DATA_DIR / "BinaryCode_backup.csv"
BANDGAP_CSV = DATA_DIR / "BandGapTable_backup.csv"

# ── General ────────────────────────────────────────────────────────────
RANDOM_SEED = 42
N_BITS = 43
N_FREQ = 2
K_ONES = 10  # exactly 10 active edges per structure
N_TOTAL = 5000
N_TRAIN_TOTAL = 3500  # train + val
N_TEST = 1500
N_VAL = 500  # carved from N_TRAIN_TOTAL
N_TRAIN = 3000  # actual training samples
WIDE_GAP_THRESHOLD = 5.0  # kHz
N_WIDTH_BINS = 10  # decile bins for stratification

# ── Forward model ──────────────────────────────────────────────────────
FWD_HIDDEN = [256, 256, 128, 64]
FWD_DROPOUT = [0.3, 0.3, 0.2, 0.2]
FWD_LR = 1e-3
FWD_WD = 1e-4
FWD_BATCH = 64
FWD_EPOCHS = 300
FWD_PATIENCE = 30
FWD_T0 = 50
FWD_TMULT = 2

# ── Inverse model ──────────────────────────────────────────────────────
INV_HIDDEN = [128, 256, 256, 128]
INV_DROPOUT = [0.2, 0.2, 0.2, 0.1]
INV_LR = 5e-4
INV_WD = 1e-4
INV_BATCH = 32
INV_EPOCHS = 300
INV_PATIENCE = 40
INV_TMAX = 300

# Temperature annealing (linear from start to end over anneal_epochs)
INV_TEMP_START = 2.0
INV_TEMP_END = 0.5
INV_TEMP_ANNEAL_EPOCHS = 200

# Loss weight schedule: (epoch_start, epoch_end, lambda_fwd, mu_card, gamma_entropy)
INV_LOSS_SCHEDULE = [
    (0, 50, 0.1, 0.1, 0.01),
    (50, 100, 0.5, 0.3, 0.05),
    (100, 200, 1.0, 0.5, 0.1),
    (200, 300, 2.0, 1.0, 0.2),
]

# ── XGBoost baseline ──────────────────────────────────────────────────
XGB_PARAMS = dict(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=RANDOM_SEED,
)

# ── Inference ──────────────────────────────────────────────────────────
N_CANDIDATES = 50
CANDIDATE_NOISE_STD = 0.1
