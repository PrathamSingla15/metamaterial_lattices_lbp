"""
Inference: Generate metamaterial lattice structure from target band gap.

Usage:
  python scripts/infer.py --lower-freq 10.5 --upper-freq 14.2
  python scripts/infer.py --lower-freq 10.5 --upper-freq 14.2 --n-candidates 50
  python scripts/infer.py --test   # Run on full test set
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import joblib
import torch

from pitn.config import (
    CHECKPOINT_DIR, N_CANDIDATES, CANDIDATE_NOISE_STD, K_ONES, RANDOM_SEED,
)
from pitn.models import ForwardNet, InverseNet
from pitn.utils import set_seed, get_device, load_checkpoint
from pitn.data import build_inverse_dataloaders
from pitn.evaluate import evaluate_inverse


def infer_single(lower_freq, upper_freq, inv_model, fwd_model, scaler, device,
                 n_candidates=N_CANDIDATES):
    """Generate candidate structures for a target band gap.

    Returns list of (binary_vector, predicted_lower, predicted_upper, mae) sorted by MAE.
    """
    target = np.array([[lower_freq, upper_freq]], dtype=np.float32)
    target_scaled = scaler.transform(target)
    target_tensor = torch.tensor(target_scaled, dtype=torch.float32).to(device)

    candidates = []
    seen = set()

    # Generate candidates with noise
    for _ in range(n_candidates):
        noise = torch.randn_like(target_tensor) * CANDIDATE_NOISE_STD
        noisy_input = target_tensor + noise

        bits = inv_model.predict(noisy_input).cpu().numpy()[0]
        bits_key = tuple(bits.astype(int))

        if bits_key not in seen:
            seen.add(bits_key)
            # Forward model prediction
            bits_tensor = torch.tensor(bits, dtype=torch.float32).unsqueeze(0).to(device)
            with torch.no_grad():
                pred_scaled = fwd_model(bits_tensor).cpu().numpy()
            pred_raw = scaler.inverse_transform(pred_scaled)[0]

            mae = abs(pred_raw[0] - lower_freq) + abs(pred_raw[1] - upper_freq)
            candidates.append((bits, pred_raw[0], pred_raw[1], mae / 2))

    # Also add the clean (no-noise) prediction
    bits = inv_model.predict(target_tensor).cpu().numpy()[0]
    bits_key = tuple(bits.astype(int))
    if bits_key not in seen:
        bits_tensor = torch.tensor(bits, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            pred_scaled = fwd_model(bits_tensor).cpu().numpy()
        pred_raw = scaler.inverse_transform(pred_scaled)[0]
        mae = abs(pred_raw[0] - lower_freq) + abs(pred_raw[1] - upper_freq)
        candidates.append((bits, pred_raw[0], pred_raw[1], mae / 2))

    # Sort by MAE
    candidates.sort(key=lambda c: c[3])
    return candidates


def run_test_set_inference(inv_model, fwd_model, scaler, device):
    """Run inference on full test set and report metrics."""
    print("\n" + "=" * 50)
    print("Running inference on test set")
    print("=" * 50)

    _, _, test_loader, _ = build_inverse_dataloaders()

    # Build training codes set for novelty check
    train_loader, _, _, _ = build_inverse_dataloaders()
    train_codes = set()
    for X_bits, _, _ in train_loader:
        for row in X_bits.numpy():
            train_codes.add(tuple(row.astype(int)))

    metrics, target_raw, recon_raw, pred_bits = evaluate_inverse(
        inv_model, fwd_model, test_loader, scaler, device, train_codes
    )

    print("\n── Test Set Inference Metrics ──")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Inference: band gap → structure")
    parser.add_argument("--lower-freq", type=float, help="Target lower frequency (kHz)")
    parser.add_argument("--upper-freq", type=float, help="Target upper frequency (kHz)")
    parser.add_argument("--n-candidates", type=int, default=N_CANDIDATES,
                        help=f"Number of candidates to generate (default {N_CANDIDATES})")
    parser.add_argument("--test", action="store_true",
                        help="Run inference on full test set")
    args = parser.parse_args()

    if not args.test and (args.lower_freq is None or args.upper_freq is None):
        parser.error("Provide --lower-freq and --upper-freq, or use --test")

    set_seed(RANDOM_SEED)
    device = get_device()

    # Load models
    scaler = joblib.load(CHECKPOINT_DIR / "scaler.pkl")
    fwd_model = ForwardNet().to(device)
    load_checkpoint(CHECKPOINT_DIR / "forward_best.pt", fwd_model)
    fwd_model.eval()

    inv_model = InverseNet().to(device)
    load_checkpoint(CHECKPOINT_DIR / "inverse_best.pt", inv_model)
    inv_model.eval()

    if args.test:
        run_test_set_inference(inv_model, fwd_model, scaler, device)
        return

    # Single target inference
    print(f"\nTarget band gap: [{args.lower_freq:.2f}, {args.upper_freq:.2f}] kHz")
    print(f"Generating {args.n_candidates} candidates...\n")

    candidates = infer_single(
        args.lower_freq, args.upper_freq,
        inv_model, fwd_model, scaler, device,
        n_candidates=args.n_candidates,
    )

    # Show top 5
    n_show = min(5, len(candidates))
    print(f"Top {n_show} candidates (ranked by forward model MAE):\n")
    for i, (bits, pred_lo, pred_hi, mae) in enumerate(candidates[:n_show]):
        active_edges = np.where(bits == 1)[0].tolist()
        print(f"  Candidate {i + 1}:")
        print(f"    Predicted band gap: [{pred_lo:.2f}, {pred_hi:.2f}] kHz")
        print(f"    MAE from target: {mae:.3f} kHz")
        print(f"    Active edges ({len(active_edges)}): {active_edges}")
        print(f"    Binary code: {''.join(map(str, bits.astype(int)))}")
        print()


if __name__ == "__main__":
    main()
