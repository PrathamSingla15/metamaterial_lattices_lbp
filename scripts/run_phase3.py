"""
Phase 3: Train Inverse Model
Usage: python scripts/run_phase3.py [--fwd-checkpoint PATH]
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pitn.config import RANDOM_SEED, CHECKPOINT_DIR
from pitn.utils import set_seed, get_device, make_output_dirs
from pitn.data import build_inverse_dataloaders
from pitn.train_inverse import train_inverse


def main():
    parser = argparse.ArgumentParser(description="Train Inverse Model (Phase 3)")
    parser.add_argument("--fwd-checkpoint", type=str, default=None,
                        help="Path to forward model checkpoint")
    args = parser.parse_args()

    set_seed(RANDOM_SEED)
    make_output_dirs()
    device = get_device()

    fwd_ckpt = Path(args.fwd_checkpoint) if args.fwd_checkpoint else None
    if fwd_ckpt is None:
        fwd_ckpt = CHECKPOINT_DIR / "forward_best.pt"

    if not fwd_ckpt.exists():
        print(f"ERROR: Forward model checkpoint not found at {fwd_ckpt}")
        print("Run Phase 1 first: python scripts/run_phase1.py")
        sys.exit(1)

    print("=" * 50)
    print("Phase 3: Inverse Model Training")
    print("=" * 50)

    train_loader, val_loader, test_loader, scaler = build_inverse_dataloaders()
    ckpt_path, metrics = train_inverse(train_loader, val_loader, test_loader,
                                       scaler, device, fwd_ckpt)

    print(f"\nInverse model checkpoint: {ckpt_path}")
    print("Phase 3 complete.")


if __name__ == "__main__":
    main()
