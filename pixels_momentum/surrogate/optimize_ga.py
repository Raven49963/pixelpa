# -*- coding: utf-8 -*-
r"""
CG2H40010F 像素化输出匹配网络 GPU 批量多岛遗传算法（GA）反向寻优 + 主动学习采样器 (v2)。

v2 修复：
  1. 多岛独立进化 (Multi-Island GA, 默认 3 岛) + Top-K 最小汉明距提升至 10，彻底解决候选版图趋同坍缩。
  2. 强化最差谐波点高反射惩罚 (max_harm_refl_pen)，杜绝 5.5–6.0 GHz 出现严重谐波凹坑通带。
  3. 配合 v2 精确无源代理模型，杜绝 eta_OMN > 100% 伪最优漏洞。
  4. 修复版图配色（浅灰=空基板 0，铜橙=铺铜 1）并把 mask_sha256 写入 ga_summary.json 供阶段 5 精确匹配。
"""

from argparse import ArgumentParser
from collections import deque
import csv
import hashlib
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from train_surrogate import (
    CoordResNetSurrogate,
    canonical_d2_key,
    draw_pixel_layout,
    predict_single_tta,
)


Z0 = 50.0


# ===================== 1. 拓扑合法性修复（与 batch_momentum.py 严格同规） =====================

def get_anchors(n: int):
    rows = [n // 2 - 1, n // 2] if n % 2 == 0 else [n // 2]
    return [(r, 0) for r in rows], [(r, n - 1) for r in rows]


def has_checkerboard(mask: np.ndarray) -> bool:
    a, b, c, d = mask[:-1, :-1], mask[:-1, 1:], mask[1:, :-1], mask[1:, 1:]
    return bool(np.any((a == d) & (b == c) & (a != b)))


def find_checkerboards(mask: np.ndarray):
    n = mask.shape[0]
    cbs = []
    for r in range(n - 1):
        for c in range(n - 1):
            sub = mask[r:r + 2, c:c + 2]
            if sub[0, 0] == 1 and sub[1, 1] == 1 and sub[0, 1] == 0 and sub[1, 0] == 0:
                cbs.append((r, c, 0))
            elif sub[0, 1] == 1 and sub[1, 0] == 1 and sub[0, 0] == 0 and sub[1, 1] == 0:
                cbs.append((r, c, 1))
    return cbs


def keep_main_component(mask: np.ndarray, left_a, right_a):
    n = mask.shape[0]
    for r, c in left_a + right_a:
        if mask[r, c] == 0:
            return None
    visited = np.zeros((n, n), dtype=bool)
    q = deque(left_a)
    for rc in left_a:
        visited[rc] = True
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and mask[nr, nc] == 1 and not visited[nr, nc]:
                visited[nr, nc] = True
                q.append((nr, nc))
    if not all(visited[rc] for rc in right_a):
        return None
    return visited.astype(np.uint8)


def repair_mask(grid: np.ndarray, rng: np.random.Generator, max_iter: int = 80):
    n = grid.shape[0]
    left_a, right_a = get_anchors(n)
    anchors = set(left_a + right_a)
    m = grid.astype(np.uint8).copy()
    for rc in anchors:
        m[rc] = 1

    if keep_main_component(m, left_a, right_a) is None:
        r = left_a[rng.integers(len(left_a))][0]
        tr = right_a[rng.integers(len(right_a))][0]
        for c in range(n):
            m[r, c] = 1
            if c < n - 1:
                step = int(rng.choice([-1, 0, 1]))
                if c >= n - 3:
                    step = int(np.sign(tr - r))
                nr = int(np.clip(r + step, 0, n - 1))
                m[min(r, nr):max(r, nr) + 1, c] = 1
                r = nr
        m[min(r, tr):max(r, tr) + 1, n - 1] = 1

    m = keep_main_component(m, left_a, right_a)
    if m is None:
        return None

    for _ in range(max_iter):
        cbs = find_checkerboards(m)
        if not cbs:
            return m
        r, c, tp = cbs[rng.integers(len(cbs))]
        ones = [(r, c), (r + 1, c + 1)] if tp == 0 else [(r, c + 1), (r + 1, c)]
        zeros = [(r, c + 1), (r + 1, c)] if tp == 0 else [(r, c), (r + 1, c + 1)]

        resolved = False
        if rng.random() < 0.5:
            rng.shuffle(ones)
            for pr, pc in ones:
                if (pr, pc) in anchors:
                    continue
                test = m.copy()
                test[pr, pc] = 0
                fixed = keep_main_component(test, left_a, right_a)
                if fixed is not None:
                    m = fixed
                    resolved = True
                    break
        if not resolved:
            zr, zc = zeros[rng.integers(len(zeros))]
            m[zr, zc] = 1
            m = keep_main_component(m, left_a, right_a)
            if m is None:
                return None
    return None


def random_valid_mask(n: int, rng: np.random.Generator) -> np.ndarray:
    while True:
        p = float(np.clip(rng.normal(0.54, 0.17), 0.22, 0.85))
        cand = (rng.random((n, n)) < p).astype(np.uint8)
        fixed = repair_mask(cand, rng)
        if fixed is not None and not has_checkerboard(fixed):
            return fixed


# ===================== 2. 目标阻抗加载与倍频程冲突清洗 =====================

def load_and_clean_targets(csv_path: Path, band_mode: str = "2to3"):
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "freq_hz": float(r["Freq_Hz"]),
                "z_opt": complex(float(r["Zopt_re"]), float(r["Zopt_im"])),
                "weight": float(r["Weight"]),
                "type": r["Type"].strip(),
            })

    cleaned = []
    seen_freqs = {}
    for r in rows:
        f_ghz = round(r["freq_hz"] / 1e9, 4)
        tp = r["type"]
        if band_mode == "2to3":
            if tp == "fundamental" and f_ghz > 3.05:
                continue
            if tp == "harmonic_2f0" and f_ghz > 6.05:
                continue
            if tp == "harmonic_3f0" and (f_ghz > 9.05 or abs(f_ghz - 6.0) < 0.05):
                continue
        elif band_mode == "2to4":
            if tp == "harmonic_2f0" and abs(f_ghz - 4.0) < 0.05:
                print("[TargetClean] 已剔除 4.0 GHz harmonic_2f0（与 4.0 GHz 基波目标冲突）")
                continue
            if tp == "harmonic_3f0" and abs(f_ghz - 6.0) < 0.05:
                print("[TargetClean] 已剔除 6.0 GHz harmonic_3f0（优先保留 3.0 GHz 的 2f0）")
                continue

        if band_mode != "raw" and f_ghz in seen_freqs:
            continue
        seen_freqs[f_ghz] = tp
        z = r["z_opt"]
        gamma = (z - Z0) / (z + Z0)
        cleaned.append({**r, "gamma_opt": gamma})

    print(f"[Targets] mode={band_mode} -> 共保留 {len(cleaned)} 个无冲突目标点:")
    for t in cleaned:
        print(
            f"  {t['freq_hz']/1e9:5.2f} GHz | {t['type']:12s} | Z={t['z_opt'].real:6.2f}{t['z_opt'].imag:+7.2f}j Ω | "
            f"|Gamma|={abs(t['gamma_opt']):.3f} (w={t['weight']})"
        )
    return cleaned


# ===================== 3. GPU 批量物理适应度评估 =====================

def build_freq_interp_weights(sim_freqs_hz: np.ndarray, target_freqs_hz: np.ndarray):
    idx_hi = np.searchsorted(sim_freqs_hz, target_freqs_hz, side="right")
    idx_hi = np.clip(idx_hi, 1, len(sim_freqs_hz) - 1)
    idx_lo = idx_hi - 1
    f_lo, f_hi = sim_freqs_hz[idx_lo], sim_freqs_hz[idx_hi]
    alpha = np.clip((target_freqs_hz - f_lo) / np.maximum(f_hi - f_lo, 1.0), 0.0, 1.0)
    return idx_lo, idx_hi, alpha.astype(np.float32)


class GAEvaluator:
    def __init__(
        self,
        models,
        sim_freqs_hz: np.ndarray,
        targets: list,
        eta_min: float = 0.88,
        eta_penalty_w: float = 4.5,
        harm_weight_scale: float = 0.40,
        unc_weight: float = 0.30,
        use_tta: bool = True,
    ):
        self.models = models
        self.device = next(models[0].parameters()).device
        self.sim_freqs_hz = sim_freqs_hz
        self.targets = targets
        self.eta_min = eta_min
        self.eta_penalty_w = eta_penalty_w
        self.harm_weight_scale = harm_weight_scale
        self.unc_weight = unc_weight
        self.use_tta = use_tta

        t_freqs = np.array([t["freq_hz"] for t in targets], dtype=np.float64)
        idx_lo, idx_hi, alpha = build_freq_interp_weights(sim_freqs_hz, t_freqs)
        self.idx_lo = torch.tensor(idx_lo, dtype=torch.long, device=self.device)
        self.idx_hi = torch.tensor(idx_hi, dtype=torch.long, device=self.device)
        self.alpha = torch.tensor(alpha, dtype=torch.float32, device=self.device).view(1, -1, 1)

        self.g_re = torch.tensor([t["gamma_opt"].real for t in targets], dtype=torch.float32, device=self.device)
        self.g_im = torch.tensor([t["gamma_opt"].imag for t in targets], dtype=torch.float32, device=self.device)
        self.is_fund = torch.tensor([t["type"] == "fundamental" for t in targets], dtype=torch.bool, device=self.device)
        self.is_harm = ~self.is_fund
        self.weights = torch.tensor([t["weight"] for t in targets], dtype=torch.float32, device=self.device)

        # 连续 2 次谐波阻带网格（封堵 4.0~6.0 GHz 任意中间频点如 5.4 GHz 凹坑）
        fund_freqs = [t["freq_hz"] for t in targets if t["type"] == "fundamental"]
        f2_lo = 2.0 * min(fund_freqs) if fund_freqs else 4.0e9
        f2_hi = 2.0 * max(fund_freqs) if fund_freqs else 6.0e9
        # 仅在 2f0 不与基波重叠时施加连续 2f0 阻带 (例如 2-3 GHz -> 4-6 GHz)
        if f2_lo >= max(fund_freqs) + 0.5e9:
            band_mask = (sim_freqs_hz >= f2_lo - 0.05e9) & (sim_freqs_hz <= f2_hi + 0.05e9)
            self.band_2f0_idx = torch.tensor(np.where(band_mask)[0], dtype=torch.long, device=self.device)
        else:
            self.band_2f0_idx = torch.tensor([], dtype=torch.long, device=self.device)

    @torch.no_grad()
    def evaluate(self, pop_np: np.ndarray):
        x = torch.from_numpy(pop_np.astype(np.float32)).to(self.device)
        preds = torch.stack([predict_single_tta(m, x, use_tta=self.use_tta) for m in self.models], dim=0)
        mean_s = preds.mean(dim=0)
        std_s = preds.std(dim=0, unbiased=False)

        s_t = (1.0 - self.alpha) * mean_s[:, self.idx_lo, :] + self.alpha * mean_s[:, self.idx_hi, :]
        std_t = (1.0 - self.alpha) * std_s[:, self.idx_lo, :] + self.alpha * std_s[:, self.idx_hi, :]

        s11_r, s11_i = s_t[..., 0], s_t[..., 1]
        s21_r, s21_i = s_t[..., 2], s_t[..., 3]
        s11_mag2 = s11_r**2 + s11_i**2
        s21_mag2 = s21_r**2 + s21_i**2
        s11_mag = torch.sqrt(s11_mag2 + 1e-8)

        # 1) 基波阻抗失配
        err_gamma = torch.sqrt((s11_r - self.g_re)**2 + (s11_i - self.g_im)**2 + 1e-10)
        fund_w = self.weights[self.is_fund]
        fund_err = (err_gamma[:, self.is_fund] * fund_w).sum(dim=1) / fund_w.sum()
        fund_err_max = err_gamma[:, self.is_fund].max(dim=1).values

        # 2) 真实网络功率传输效率 eta_OMN = |S21|^2 / (1 - |S11|^2)
        eta_omn = s21_mag2 / torch.clamp(1.0 - s11_mag2, min=1e-3)
        eta_fund = eta_omn[:, self.is_fund]
        eta_min_fund = eta_fund.min(dim=1).values
        eta_pen = torch.relu(self.eta_min - eta_fund).mean(dim=1) + torch.relu(self.eta_min - eta_min_fund)

        # 3) 谐波阻抗 + 连续 2f0 阻带高反射强约束（彻底封堵 5.4 GHz 等中间频点谐波泄漏凹坑）
        if self.is_harm.any():
            harm_w = self.weights[self.is_harm]
            harm_gamma_err = (err_gamma[:, self.is_harm] * harm_w).sum(dim=1) / harm_w.sum()
            harm_s11_min = s11_mag[:, self.is_harm].min(dim=1).values
            harm_refl_pen = torch.relu(0.88 - s11_mag[:, self.is_harm]).mean(dim=1) + 2.0 * torch.relu(0.85 - harm_s11_min)
            harm_loss = harm_gamma_err + 1.5 * harm_refl_pen
        else:
            harm_loss = torch.zeros_like(fund_err)
            harm_s11_min = torch.ones_like(fund_err)

        if len(self.band_2f0_idx) > 0:
            s11_2f0 = mean_s[:, self.band_2f0_idx, :]
            s11_2f0_mag = torch.sqrt(s11_2f0[..., 0]**2 + s11_2f0[..., 1]**2 + 1e-8)
            band_2f0_min = s11_2f0_mag.min(dim=1).values
            band_2f0_pen = torch.relu(0.88 - s11_2f0_mag).mean(dim=1) + 2.5 * torch.relu(0.86 - band_2f0_min)
            harm_loss = harm_loss + 1.4 * band_2f0_pen
            harm_s11_min = torch.minimum(harm_s11_min, band_2f0_min)

        unc_fund = std_t[:, self.is_fund, :].mean(dim=(1, 2))
        unc_all = std_s.mean(dim=(1, 2))

        fitness = (
            fund_err
            + 0.35 * fund_err_max
            + self.eta_penalty_w * eta_pen
            + self.harm_weight_scale * harm_loss
            + self.unc_weight * unc_fund
        )
        return fitness.cpu().numpy(), {
            "fitness": fitness.cpu().numpy(),
            "fund_err": fund_err.cpu().numpy(),
            "fund_err_max": fund_err_max.cpu().numpy(),
            "eta_min_fund": eta_min_fund.cpu().numpy(),
            "harm_s11_min": harm_s11_min.cpu().numpy(),
            "unc_fund": unc_fund.cpu().numpy(),
            "unc_all": unc_all.cpu().numpy(),
            "mean_s": mean_s.cpu().numpy(),
        }


# ===================== 4. 多岛多样性 GA + 主动学习批次导出 =====================

def crossover_and_mutate(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator, mut_rate: float):
    n = p1.shape[0]
    child = p1.copy()
    if rng.random() < 0.5:
        cut = int(rng.integers(1, n))
        child[cut:, :] = p2[cut:, :]
    else:
        r0, r1 = sorted(rng.integers(0, n, size=2))
        c0, c1 = sorted(rng.integers(0, n, size=2))
        child[r0:r1 + 1, c0:c1 + 1] = p2[r0:r1 + 1, c0:c1 + 1]
    flip = rng.random((n, n)) < mut_rate
    child = np.bitwise_xor(child, flip.astype(np.uint8))
    return repair_mask(child, rng)


def min_d2_hamming(m1: np.ndarray, m2: np.ndarray) -> int:
    """在 D2 对称群下计算两版图的最小汉明距，避免上下翻转算成两个不同方案。"""
    return min(
        int(np.sum(m1 != m2)),
        int(np.sum(m1 != m2[::-1, :])),
    )


def select_diverse_top(pool_masks, pool_fit, k: int, min_hamming: int = 10, exclude_hashes=None):
    exclude_hashes = set(exclude_hashes or [])
    order = np.argsort(pool_fit)
    chosen = []
    chosen_hashes = set()

    for thresh in (min_hamming, max(6, min_hamming - 3), 4, 1):
        for idx in order:
            if len(chosen) >= k:
                return chosen
            m = pool_masks[idx]
            h = canonical_d2_key(m).hex()
            if h in exclude_hashes or h in chosen_hashes:
                continue
            if all(min_d2_hamming(m, pool_masks[c]) >= thresh for c in chosen):
                chosen.append(int(idx))
                chosen_hashes.add(h)
    return chosen


def save_ga_report(top_masks, top_s, top_info, freq_hz, targets, save_path: Path):
    f_ghz = freq_hz / 1e9
    n_show = min(6, len(top_masks))
    fig, axes = plt.subplots(n_show, 3, figsize=(14, 3.4 * n_show), dpi=140)
    if n_show == 1:
        axes = np.expand_dims(axes, axis=0)

    theta = np.linspace(0, 2 * np.pi, 200)
    fund_t = [t for t in targets if t["type"] == "fundamental"]
    harm_t = [t for t in targets if t["type"] != "fundamental"]
    f_lo, f_hi = min(t["freq_hz"] for t in fund_t) / 1e9, max(t["freq_hz"] for t in fund_t) / 1e9
    fm = (f_ghz >= f_lo - 0.05) & (f_ghz <= f_hi + 0.05)

    for i in range(n_show):
        s = top_s[i]
        info = top_info[i]
        s11 = s[:, 0] + 1j * s[:, 1]
        s21 = s[:, 2] + 1j * s[:, 3]
        denom = 1.0 - np.abs(s11) ** 2
        # 当 |S11| > 0.96（全反射谐波区）时 0/0 比值无意义，设为 NaN 避免假尖峰
        eta = np.where(denom > 0.06, (np.abs(s21) ** 2) / np.maximum(denom, 1e-4), np.nan)

        draw_pixel_layout(
            axes[i, 0],
            top_masks[i],
            title=f"Rank #{i+1} | Fit={info['fitness']:.3f} | Fill={top_masks[i].mean()*100:.1f}%",
        )

        ax = axes[i, 1]
        ax.plot(np.cos(theta), np.sin(theta), "k-", lw=0.8, alpha=0.5)
        ax.axhline(0, color="gray", lw=0.5)
        ax.axvline(0, color="gray", lw=0.5)
        ax.plot(s11[fm].real, s11[fm].imag, "b-o", ms=3, lw=1.8, label=f"Pred S11 ({f_lo:.1f}-{f_hi:.1f}G)")
        ax.scatter(
            [t["gamma_opt"].real for t in fund_t],
            [t["gamma_opt"].imag for t in fund_t],
            c="red", marker="*", s=90, zorder=5, label="Target Fund",
        )
        if harm_t:
            ax.scatter(
                [t["gamma_opt"].real for t in harm_t],
                [t["gamma_opt"].imag for t in harm_t],
                c="green", marker="x", s=50, zorder=5, label="Target Harm",
            )
        ax.set_aspect("equal")
        ax.set_xlim(-1.08, 1.08)
        ax.set_ylim(-1.08, 1.08)
        ax.set_title(f"Fund |dG|={info['fund_err']:.3f} (max {info['fund_err_max']:.3f})")
        ax.legend(fontsize=7, loc="lower left")

        ax = axes[i, 2]
        ax.plot(f_ghz, np.clip(eta, 0, 1.02) * 100.0, "b-", lw=1.7, label="eta_OMN (%)")
        ax.plot(f_ghz, np.abs(s11) * 100.0, "r--", lw=1.3, label="|S11| (%)")
        ax.axvspan(f_lo, f_hi, color="#fef3c7", alpha=0.45)
        ax.axhline(88.0, color="g", ls=":", lw=1.2, label="88% Ref")
        ax.set_ylim(0, 105)
        ax.set_xlabel("Frequency (GHz)")
        ax.set_ylabel("Percent (%)")
        ax.set_title(f"min eta={info['eta_min_fund']*100:.1f}% | harm|S11|>={info['harm_s11_min']*100:.0f}% | unc={info['unc_fund']:.4f}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="lower right")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[Plot] Top 候选寻优报告图已保存 -> {save_path}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("surrogate_ensemble.pt"))
    parser.add_argument("--target", type=Path, default=Path("target_zopt.csv"))
    parser.add_argument("--band-mode", choices=("2to3", "2to4", "raw"), default="2to3")
    parser.add_argument("--islands", type=int, default=3, help="独立进化岛屿数（确保发现多类不同拓扑）")
    parser.add_argument("--pop-size", type=int, default=260)
    parser.add_argument("--generations", type=int, default=160)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--min-hamming", type=int, default=10, help="Top-K 候选之间的最小汉明距离")
    parser.add_argument("--al-top", type=int, default=15)
    parser.add_argument("--al-unc", type=int, default=15)
    parser.add_argument("--eta-min", type=float, default=0.88)
    parser.add_argument("--out-dir", type=Path, default=Path("ga_outputs"))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.model, map_location="cpu", weights_only=True)
    grid_size = int(ckpt["grid_size"])
    freq_hz = np.asarray(ckpt["freq_hz"], dtype=np.float64)
    seen_hashes = set(ckpt.get("seen_canonical_hashes", []))

    use_spectral_attn = bool(ckpt.get("use_spectral_attn", ckpt.get("arch_version", 2) >= 3))
    models = []
    for sd in ckpt["models_state_dict"]:
        m = CoordResNetSurrogate(
            grid_size=grid_size,
            num_freqs=len(freq_hz),
            head_hidden=int(ckpt["head_hidden"]),
            head_dropout=float(ckpt["head_dropout"]),
            use_spectral_attn=use_spectral_attn,
        ).to(device)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    print(f"[Model] 已加载 {len(models)} 成员 v{ckpt.get('arch_version', 1)} 代理模型 (SpectralAttn={use_spectral_attn}, {device}), grid={grid_size}x{grid_size}")

    targets = load_and_clean_targets(args.target, band_mode=args.band_mode)
    evaluator = GAEvaluator(models, freq_hz, targets, eta_min=args.eta_min)

    archive_masks = {}
    archive_records = {}

    t0 = time.time()
    for island in range(args.islands):
        rng = np.random.default_rng(args.seed + island * 997)
        pop = np.stack([random_valid_mask(grid_size, rng) for _ in range(args.pop_size)], axis=0)
        for gen in range(1, args.generations + 1):
            fit, det = evaluator.evaluate(pop)
            order = np.argsort(fit)

            for idx in order[: max(30, args.pop_size // 4)]:
                m = pop[idx]
                h = canonical_d2_key(m).hex()
                if h not in archive_masks:
                    archive_masks[h] = m.copy()
                    archive_records[h] = {
                        "island": island,
                        "mask_sha256": hashlib.sha256(m.tobytes()).hexdigest(),
                        "canonical_hash": h,
                        "fitness": float(fit[idx]),
                        "fund_err": float(det["fund_err"][idx]),
                        "fund_err_max": float(det["fund_err_max"][idx]),
                        "eta_min_fund": float(det["eta_min_fund"][idx]),
                        "harm_s11_min": float(det["harm_s11_min"][idx]),
                        "unc_fund": float(det["unc_fund"][idx]),
                        "unc_all": float(det["unc_all"][idx]),
                    }

            if gen == 1 or gen % 40 == 0 or gen == args.generations:
                best = order[0]
                print(
                    f"  [Island {island} Gen {gen:03d}/{args.generations}] best_fit={fit[best]:.4f} | "
                    f"fund_err={det['fund_err'][best]:.4f} (max={det['fund_err_max'][best]:.4f}) | "
                    f"min_eta={det['eta_min_fund'][best]*100:.1f}% | harm|S11|>={det['harm_s11_min'][best]*100:.0f}% | "
                    f"unc={det['unc_fund'][best]:.4f}"
                )

            next_pop = [pop[i].copy() for i in order[:8]]
            n_inject = int(args.pop_size * (0.22 * (1.0 - 0.65 * gen / args.generations)))
            for _ in range(n_inject):
                next_pop.append(random_valid_mask(grid_size, rng))

            mut_rate = 0.09 - 0.055 * (gen / args.generations)
            while len(next_pop) < args.pop_size:
                t1 = rng.integers(0, args.pop_size, size=4)
                t2 = rng.integers(0, args.pop_size, size=4)
                p1 = pop[t1[np.argmin(fit[t1])]]
                p2 = pop[t2[np.argmin(fit[t2])]]
                child = crossover_and_mutate(p1, p2, rng, mut_rate)
                if child is not None:
                    next_pop.append(child)
            pop = np.stack(next_pop[:args.pop_size], axis=0)

    print(f"[GA] {args.islands} 岛进化完成，耗时 {time.time()-t0:.1f}s，归档独特候选 {len(archive_masks)} 个")

    keys = list(archive_masks.keys())
    all_masks = np.stack([archive_masks[k] for k in keys], axis=0)
    all_fit = np.array([archive_records[k]["fitness"] for k in keys], dtype=np.float64)
    all_unc = np.array([archive_records[k]["unc_fund"] for k in keys], dtype=np.float64)

    top_idxs = select_diverse_top(all_masks, all_fit, k=args.top_k, min_hamming=args.min_hamming)
    top_masks = all_masks[top_idxs]
    _, top_det = evaluator.evaluate(top_masks)
    top_info = [archive_records[keys[i]] for i in top_idxs]

    al_top_idxs = select_diverse_top(all_masks, all_fit, k=args.al_top, min_hamming=7, exclude_hashes=seen_hashes)
    al_used_hashes = seen_hashes | {keys[i] for i in al_top_idxs}
    fit_cutoff = np.percentile(all_fit, 25)
    unc_score = np.where(all_fit <= fit_cutoff, -all_unc, 1e9)
    al_unc_idxs = select_diverse_top(all_masks, unc_score, k=args.al_unc, min_hamming=7, exclude_hashes=al_used_hashes)
    al_idxs = al_top_idxs + al_unc_idxs
    al_masks = all_masks[al_idxs]
    al_info = [archive_records[keys[i]] for i in al_idxs]

    np.save(args.out_dir / "ga_top_candidates.npy", top_masks.astype(np.uint8), allow_pickle=False)
    np.save(args.out_dir / "ga_al_batch.npy", al_masks.astype(np.uint8), allow_pickle=False)

    summary = {
        "band_mode": args.band_mode,
        "top_k": len(top_masks),
        "al_batch_size": len(al_masks),
        "al_from_top": len(al_top_idxs),
        "al_from_high_unc": len(al_unc_idxs),
        "top_candidates": [
            {"rank": r + 1, "fill_ratio": float(top_masks[r].mean()), **top_info[r]}
            for r in range(len(top_masks))
        ],
        "al_candidates": [
            {"al_idx": r, "fill_ratio": float(al_masks[r].mean()), **al_info[r]}
            for r in range(len(al_masks))
        ],
    }
    (args.out_dir / "ga_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    save_ga_report(top_masks, top_det["mean_s"], top_info, freq_hz, targets, args.out_dir / "ga_top_report.png")

    dists = [min_d2_hamming(top_masks[i], top_masks[j]) for i in range(len(top_masks)) for j in range(i + 1, len(top_masks))]
    print(f"[Save] Top-{len(top_masks)} 签核候选 (最小D2汉明距={min(dists)}) -> {args.out_dir / 'ga_top_candidates.npy'}")
    print(f"[Save] 主动学习回流批次 ({len(al_masks)} 组) -> {args.out_dir / 'ga_al_batch.npy'}")


if __name__ == "__main__":
    main()
