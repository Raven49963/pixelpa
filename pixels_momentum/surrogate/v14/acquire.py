"""Finite-pool constrained batch noisy EHVI with a matrix-normal linear residual posterior."""

import numpy as np

from .model import BASE, TARGET


def basis(m, spread):
    z = (m - TARGET) / [4, 6, 0.65, 2]
    u = np.log1p(spread / BASE)
    return np.column_stack([np.ones(len(m)), np.clip(z, -3, 3), np.clip(u, 0, 3)])


def posterior(bank, m, spread, rng, n=256):
    # Noisy ADS observations y = predictor + phi B + eps. Ridge prior precision 12.
    x = basis(bank["pred"], bank["spread"])
    y = bank["truth"] - bank["pred"]
    z = basis(m, spread)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(z).all():
        raise ValueError("Invalid design matrix")
    precision = x.T @ x + 12 * np.eye(x.shape[1])
    beta = np.linalg.solve(precision, x.T @ y)
    residual = y - x @ beta
    noise = np.linalg.cholesky(residual.T @ residual / len(x) + np.diag((0.08 * BASE) ** 2))
    w = np.linalg.cholesky(np.linalg.inv(precision))
    b = beta + w @ rng.normal(size=(n, len(beta), 4)) @ noise.T
    # Shared latent draws across baseline and batch, with joint residuals across metrics.
    front = bank["pred"] + x @ b
    samples = m + z @ b + (rng.normal(size=(n, len(z), 4)) @ noise.T)
    return samples, front, z, precision


def rectangle(samples):
    # Width, height of a dominated rectangle relative to the two PAE floors.
    m = (samples - TARGET) * [1, 1, 1, -1]
    return np.where((m >= 0).all(-1, keepdims=True), m[..., :2], 0.0)


def gain(points, front):
    """2-D exact incremental hypervolume per draw and per candidate."""
    result = points[..., 0] * points[..., 1]
    # Subtract the area already covered in strips ordered by increasing width.
    order = np.argsort(front[..., 0], axis=1)
    f = np.take_along_axis(front, order[..., None], axis=1)
    heights = np.maximum.accumulate(f[:, ::-1, 1], axis=1)[:, ::-1]
    left = np.zeros((len(f), 1))
    for i in range(f.shape[1]):
        right = f[:, i, 0:1]
        length = np.maximum(0, np.minimum(points[..., 0], right) - left)
        result -= length * np.minimum(points[..., 1], heights[:, i : i + 1])
        left = right
    return np.maximum(0, result).mean(0)


def select(bank, pred, count, seed, conflicts=None, observed=None):
    """Reserve the last third for exact sequential D-optimal design."""
    samples, front, z, precision = posterior(
        bank, pred["metrics"], pred["spread"], np.random.default_rng(seed)
    )
    if observed is not None:
        # Additional measured incumbents, treated as fixed observations.
        front = np.concatenate(
            [front, np.broadcast_to(observed, (len(samples), len(observed), 4))], axis=1
        )
    points = rectangle(samples)
    front = rectangle(front)
    front = front[:, (front[..., 0] > 0).any(0)]
    ok = (((samples - TARGET) * [1, 1, 1, -1]) >= 0).all(2)
    probability = ok.mean(0)
    violation = np.maximum(0, (TARGET - samples) * [1, 1, 1, -1] / BASE).sum(2).mean(0)
    blocked = np.zeros(len(z), bool)
    selected = []
    log = []
    for step in range(count):
        inv = np.linalg.inv(precision)
        info = np.log1p(((z @ inv) * z).sum(1))
        improvement = gain(points, front)
        if step >= count - max(1, count // 3) and count > 1:
            method = "D-optimal"
            utility = info
        else:
            method = "constrained noisy EHVI"
            utility = improvement
            if not (utility[~blocked] > 1e-10).any():
                method = "feasibility fallback"
                utility = probability + 0.001 / (1 + violation)
        if blocked.all():
            raise ValueError("Insufficient distinct candidates")
        i = int(np.argmax(np.where(blocked, -np.inf, utility)))
        selected.append(i)
        log.append(
            {
                "index": i,
                "method": method,
                "p_feasible": float(probability[i]),
                "delta_hv": float(improvement[i]),
                "delta_logdet": float(info[i]),
            }
        )
        precision += np.outer(z[i], z[i])
        front = np.concatenate([front, points[:, i : i + 1]], axis=1)
        blocked[i] = True
        if conflicts is not None:
            blocked |= conflicts[i]
    return selected, log
