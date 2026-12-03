"""Fine-tune a released C4 ensemble on independently labeled full-band and dense EM sweeps."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from em_checkpoints import load_em_family
from optimize_ga import build_freq_interp_weights
from research_em_v7 import CoordResNetV7Compact


def read_examples(path, grid):
    with np.load(path, allow_pickle=False) as data:
        masks, targets, dense = (data[k] for k in ("pixels", "s6", "dense_s6"))
        dense_grid = np.linspace(2e9, 3.6e9, 65)
        if not (data["freq_hz"].shape == grid.shape and data["dense_freq_hz"].shape == dense_grid.shape
                and np.allclose(data["freq_hz"], grid, rtol=0, atol=5)
                and np.allclose(data["dense_freq_hz"], dense_grid, rtol=0, atol=5)):
            raise ValueError(f"Frequency grid differs in {path}")
        if (masks.shape != (len(masks), 8, 8) or not len(masks) or not np.isin(masks, [0, 1]).all()
                or targets.shape != (len(masks), 80, 6) or dense.shape != (len(masks), 65, 6)
                or not np.isfinite(targets).all() or not np.isfinite(dense).all()):
            raise ValueError(f"Invalid masks or EM labels in {path}")
        return tuple(torch.from_numpy(x.astype(np.float32)) for x in (masks, targets, dense))


def check_separation(train, validation):
    variants = torch.cat([validation, validation.flip([1]), validation.flip([2]), validation.flip([1, 2])])
    for mask in train:
        if (variants != mask).sum((1, 2)).min().item() < 7:
            raise ValueError("Train and validation include layouts separated by fewer than seven pixels under reflections.")


def batch_loss(model, inputs, config):
    masks, targets, dense = inputs
    full_pred, _, _, dense_pred, _ = model.forward_with_dense(masks, *config)
    return F.smooth_l1_loss(full_pred, targets, beta=0.04) + 0.28 * F.smooth_l1_loss(dense_pred, dense, beta=0.04)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "train", "validation", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.out.exists() or args.epochs < 1 or args.batch_size < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("Use a new output file and positive, finite training settings.")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    models, grid = load_em_family(args.checkpoint, device)
    if not isinstance(models[0], CoordResNetV7Compact):
        parser.error("This training recipe expects a C4 checkpoint.")
    train = read_examples(args.train, grid)
    val = read_examples(args.validation, grid)
    check_separation(train[0], val[0])
    frequencies = np.linspace(2e9, 3.6e9, 65)
    lo, hi, frac = build_freq_interp_weights(grid, frequencies)
    config = [torch.as_tensor(x, device=device, dtype=dtype) for x, dtype in zip(
        ((frequencies - 0.5e9) / 11.5e9, lo, hi, frac), (torch.float32, torch.long, torch.long, torch.float32))]
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    for i, model in enumerate(models):
        torch.manual_seed(args.seed + i)
        model.requires_grad_(True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.03)

        @torch.no_grad()
        def validation_loss():
            model.eval()
            total = 0.0
            for start in range(0, len(val[0]), args.batch_size):
                batch = [x[start:start + args.batch_size].to(device) for x in val]
                total += len(batch[0]) * batch_loss(model, batch, config).item()
            return total / len(val[0])

        best = validation_loss()
        for epoch in range(args.epochs):
            model.train()
            for idx in torch.randperm(len(train[0])).split(args.batch_size):
                optimizer.zero_grad(set_to_none=True)
                loss = batch_loss(model, [x[idx].to(device) for x in train], config)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
            metric = validation_loss()
            if metric < best:
                best = metric
                checkpoint["models_state_dict"][i] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"member={i + 1} epoch={epoch + 1} validation={metric:.6f} best={best:.6f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as stream:
        torch.save(checkpoint, stream)


if __name__ == "__main__":
    main()
