"""Export a 50-ohm reciprocal two-port prediction from an 8x8 copper mask."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from em_checkpoints import load_em_family
from loss_fidelity_utils import predict_ensemble_energy
from verify_candidates import write_touchstone_s2p


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mask", type=Path, help="Binary 8x8 mask saved as a NumPy .npy file")
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).resolve().parent
                        / "uwb_0p5_4g" / "surrogate_v5_uwb_0p5_4g.pt")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    mask = np.load(args.mask, allow_pickle=False)
    if mask.shape != (8, 8) or not np.isin(mask, [0, 1]).all():
        parser.error("mask must be a binary 8x8 NumPy array")
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found at {args.checkpoint}. See the README for downloads.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    models, frequencies = load_em_family(args.checkpoint, torch.device(args.device))
    center, _, _ = predict_ensemble_energy(models, torch.from_numpy(mask.astype(np.float32))[None])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_touchstone_s2p(args.out, frequencies, center[0].numpy(),
                         comment=f"Surrogate prediction from {args.checkpoint.name}")
    print(f"Wrote {len(frequencies)} frequency samples to {args.out}")


if __name__ == "__main__":
    main()

