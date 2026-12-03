"""Search paired 8x8 matching networks with a released passive ensemble and active PA core."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from em_checkpoints import load_em_family, predict_em_center
from optimize_ga import crossover_and_mutate, random_valid_mask
from research_pa import evaluate_pa_from_s6, load_full_pa_active


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--active", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New directory for the best pair and its predictions")
    parser.add_argument("--freq-ghz", nargs="+", type=float, default=[2.2, 2.3, 2.4, 2.5, 2.6, 2.7])
    parser.add_argument("--drive-dbm", type=float, default=29.0)
    parser.add_argument("--min-pae", type=float, default=50.0)
    parser.add_argument("--avg-pae", type=float, default=58.0)
    parser.add_argument("--min-pout", type=float, default=38.5)
    parser.add_argument("--max-s11", type=float, help="Optional worst large-signal input reflection limit in dB")
    parser.add_argument("--population", type=int, default=96)
    parser.add_argument("--generations", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    freq = np.array(args.freq_ghz)
    limits = [args.drive_dbm, args.min_pae, args.avg_pae, args.min_pout]
    if args.max_s11 is not None:
        limits.append(args.max_s11)
    if not np.isfinite(limits).all() or not np.isfinite(freq).all() or (np.diff(freq) <= 0).any():
        parser.error("Supply finite targets and strictly increasing frequencies.")
    if (freq < 2.2).any() or (freq > 2.7).any():
        parser.error("This narrowband entry point supports 2.2 through 2.7 GHz.")
    if args.population < 4 or args.generations < 1 or args.seed < 0 or args.out.exists():
        parser.error("Use population >= 4, generations >= 1, a nonnegative seed and a new output directory.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    models, grid = load_em_family(args.checkpoint, device)
    active = load_full_pa_active(args.active, device)
    spec = dict(f_eval_ghz=args.freq_ghz, pavs_gen_dbm=args.drive_dbm)
    rng = np.random.default_rng(args.seed)
    pop = np.stack([[random_valid_mask(8, rng), random_valid_mask(8, rng)] for _ in range(args.population)])
    elite_count = max(2, args.population // 5)
    for gen in range(args.generations):
        masks, idx = np.unique(pop.reshape(-1, 8, 8), axis=0, return_inverse=True)
        s, _ = predict_em_center(models, masks, device)
        indices = idx.reshape(-1, 2)
        result = evaluate_pa_from_s6(s[indices[:, 0]], s[indices[:, 1]], active, grid, device, spec)
        penalty = (2.2 * np.maximum(0, args.min_pae - result["min_pae"])
                   + 2.0 * np.maximum(0, args.avg_pae - result["avg_pae"])
                   + 10.0 * np.maximum(0, args.min_pout - result["min_pout"]))
        if args.max_s11 is not None:
            penalty += 3.0 * np.maximum(0, result["max_s11"] - args.max_s11)
        score = result["avg_pae"] + 0.7 * result["min_pae"] + 1.5 * result["min_pout"] - penalty
        if not np.isfinite(score).all():
            raise ValueError("A candidate produced non-finite PA metrics.")
        order = np.lexsort((-score, penalty > 0))
        if gen + 1 == args.generations:
            break
        elites = pop[order[:elite_count]]
        next_pop = list(elites)
        while len(next_pop) < args.population:
            a, b = elites[rng.integers(elite_count, size=2)]
            child = [crossover_and_mutate(x, y, rng, 0.075) for x, y in zip(a, b)]
            if all(x is not None for x in child):
                next_pop.append(np.stack(child))
        pop = np.stack(next_pop)

    best = order[0]
    args.out.mkdir(parents=True, exist_ok=False)
    np.save(args.out / "imn.npy", pop[best, 0])
    np.save(args.out / "omn.npy", pop[best, 1])
    report = dict(parameters={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  predicted_meets_targets=bool(penalty[best] == 0),
                  predicted={k: v[best].tolist() for k, v in result.items()})
    (args.out / "prediction.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
