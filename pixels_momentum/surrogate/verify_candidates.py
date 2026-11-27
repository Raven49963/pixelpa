# -*- coding: utf-8 -*-
r"""
阶段 5A：候选像素版图真实 ADS Momentum 复核 + Touchstone (.s2p) 导出（使用 ADS Python 运行）。

功能：
  1. 读取在 ADS 中跑完真值的候选样本（例如 al_round1/results/samples/px_*.npz）
  2. 将每个候选导出为标准 Touchstone .s2p（GHz / RI / 50 Ohm），可直接拖进 ADS 原理图或交给 run_hb_signoff.py
  3. 用与 optimize_ga.py 完全一致的物理指标（|S11 - Gamma_opt|、真实传输效率 eta_OMN、谐波 |S11|）
     评估真值表现，并与 ga_summary.json 中的代理预测值逐项对比，决定是否继续主动学习
  4. 生成 em_verification_report.png 与 em_verification_summary.csv

用法：
  & "ads-python" verify_candidates.py `
    --samples-dir "..\al_round1\results\samples" `
    --plan "..\al_round1\pixels_plan.npy" `
    --band-mode 2to3 `
    --ga-summary "ga_summary.json"
"""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np

from pack_for_colab import compute_max_sv


HERE = Path(__file__).resolve().parent
PIXELS_ROOT = HERE.parent
DEFAULT_TARGET_CSV = PIXELS_ROOT.parent / "target_zopt.csv"
Z0 = 50.0
COPPER_CMAP = ListedColormap(["#f3f4f6", "#c26d27"])


def load_clean_targets(csv_path: Path, band_mode: str = "2to3"):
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
    seen = set()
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
                continue
            if tp == "harmonic_3f0" and abs(f_ghz - 6.0) < 0.05:
                continue
        if band_mode != "raw" and f_ghz in seen:
            continue
        seen.add(f_ghz)
        z = r["z_opt"]
        cleaned.append({**r, "gamma_opt": (z - Z0) / (z + Z0)})
    return cleaned


def write_touchstone_s2p(out_path: Path, freq_hz: np.ndarray, s6: np.ndarray, comment: str = ""):
    """导出标准 2 端口 Touchstone (.s2p)：GHz, S, RI, R 50（互易 S12=S21，含 float64 严格无源校验）。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    s6_f64 = np.asarray(s6, dtype=np.float64).copy()
    s11c = s6_f64[:, 0] + 1j * s6_f64[:, 1]
    s21c = s6_f64[:, 2] + 1j * s6_f64[:, 3]
    s22c = s6_f64[:, 4] + 1j * s6_f64[:, 5]
    smat = np.stack([np.stack([s11c, s21c], axis=-1), np.stack([s21c, s22c], axis=-1)], axis=-2)
    sv_max = np.linalg.svd(smat, compute_uv=False)[:, 0]
    s6_f64 = s6_f64 / np.maximum(sv_max / 0.99990, 1.0)[:, None]
    lines = [
        "! Two-port data exported by RF ADS Surrogate",
        f"! {comment}" if comment else "! 8x8 Pixelated PA Output Matching Network (RO4350B 20mil)",
        "# GHz S RI R 50.0",
    ]
    for f, row in zip(freq_hz, s6_f64):
        r11, i11, r21, i21, r22, i22 = [float(x) for x in row]
        # 标准 2-port Touchstone 列序: Freq S11_re S11_im S21_re S21_im S12_re S12_im S22_re S22_im
        lines.append(
            f"{f / 1e9:.9f} {r11:.8e} {i11:.8e} {r21:.8e} {i21:.8e} "
            f"{r21:.8e} {i21:.8e} {r22:.8e} {i22:.8e}"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def eval_true_em_metrics(freq_hz: np.ndarray, s6: np.ndarray, targets: list):
    s11 = s6[:, 0] + 1j * s6[:, 1]
    s21 = s6[:, 2] + 1j * s6[:, 3]

    def interp_c(arr, f_t):
        return complex(np.interp(f_t, freq_hz, arr.real), np.interp(f_t, freq_hz, arr.imag))

    fund_errs, fund_ws, fund_etas = [], [], []
    harm_errs, harm_ws, harm_mags = [], [], []
    for t in targets:
        g11 = interp_c(s11, t["freq_hz"])
        g21 = interp_c(s21, t["freq_hz"])
        err = abs(g11 - t["gamma_opt"])
        if t["type"] == "fundamental":
            fund_errs.append(err)
            fund_ws.append(t["weight"])
            eta = (abs(g21) ** 2) / max(1.0 - abs(g11) ** 2, 1e-4)
            fund_etas.append(eta)
        else:
            harm_errs.append(err)
            harm_ws.append(t["weight"])
            harm_mags.append(abs(g11))

    fund_err = float(np.average(fund_errs, weights=fund_ws))
    fund_err_max = float(np.max(fund_errs))
    eta_min_fund = float(np.min(fund_etas))
    eta_mean_fund = float(np.mean(fund_etas))
    harm_err = float(np.average(harm_errs, weights=harm_ws)) if harm_errs else 0.0
    harm_s11_min = float(np.min(harm_mags)) if harm_mags else 1.0
    max_sv = compute_max_sv(s6)
    # 综合排序分（越小越好）
    score = fund_err + 0.35 * fund_err_max + 4.0 * max(0.0, 0.88 - eta_min_fund) + 0.35 * harm_err
    return {
        "em_score": score,
        "em_fund_err": fund_err,
        "em_fund_err_max": fund_err_max,
        "em_eta_min_fund": eta_min_fund,
        "em_eta_mean_fund": eta_mean_fund,
        "em_harm_err": harm_err,
        "em_harm_s11_min": harm_s11_min,
        "em_max_sv": max_sv,
    }


def plot_verification(records, masks_by_idx, s6_by_idx, freq_hz, targets, save_path: Path):
    n_show = min(6, len(records))
    fig, axes = plt.subplots(n_show, 3, figsize=(14, 3.4 * n_show), dpi=140)
    if n_show == 1:
        axes = np.expand_dims(axes, axis=0)

    f_ghz = freq_hz / 1e9
    theta = np.linspace(0, 2 * np.pi, 200)
    fund_t = [t for t in targets if t["type"] == "fundamental"]
    harm_t = [t for t in targets if t["type"] != "fundamental"]
    f_lo, f_hi = min(t["freq_hz"] for t in fund_t) / 1e9, max(t["freq_hz"] for t in fund_t) / 1e9
    fm = (f_ghz >= f_lo - 0.05) & (f_ghz <= f_hi + 0.05)

    for row_i, rec in enumerate(records[:n_show]):
        idx = rec["idx"]
        s6 = s6_by_idx[idx]
        s11 = s6[:, 0] + 1j * s6[:, 1]
        s21 = s6[:, 2] + 1j * s6[:, 3]
        eta = (np.abs(s21) ** 2) / np.maximum(1.0 - np.abs(s11) ** 2, 1e-4)

        ax = axes[row_i, 0]
        if idx in masks_by_idx:
            m_img = masks_by_idx[idx]
            n_g = m_img.shape[0]
            mid = (n_g - 1) / 2.0
            ax.imshow(m_img, origin="lower", cmap=COPPER_CMAP, vmin=0, vmax=1)
            ax.add_patch(Rectangle((-1.2, mid - 0.35), 0.72, 0.70, facecolor="#7c2d12", edgecolor="none"))
            ax.add_patch(Rectangle((n_g - 0.52, mid - 0.35), 0.72, 0.70, facecolor="#7c2d12", edgecolor="none"))
            ax.set_xlim(-1.25, n_g + 0.25)
            ax.set_ylim(-0.5, n_g - 0.5)
            ax.set_aspect("equal")
        ax.set_title(f"EM Rank #{row_i+1} (px_{idx:04d}) | Score={rec['em_score']:.3f}")
        ax.set_xticks([])
        ax.set_yticks([])

        ax = axes[row_i, 1]
        ax.plot(np.cos(theta), np.sin(theta), "k-", lw=0.8, alpha=0.5)
        ax.axhline(0, color="gray", lw=0.5)
        ax.axvline(0, color="gray", lw=0.5)
        ax.plot(s11[fm].real, s11[fm].imag, "b-o", ms=3, lw=1.8, label="True EM S11")
        ax.scatter(
            [t["gamma_opt"].real for t in fund_t],
            [t["gamma_opt"].imag for t in fund_t],
            c="red", marker="*", s=95, zorder=5, label="Target Fund",
        )
        if harm_t:
            ax.scatter(
                [t["gamma_opt"].real for t in harm_t],
                [t["gamma_opt"].imag for t in harm_t],
                c="green", marker="x", s=55, zorder=5, label="Target Harm",
            )
        ax.set_aspect("equal")
        ax.set_xlim(-1.08, 1.08)
        ax.set_ylim(-1.08, 1.08)
        ax.set_title(f"True |dG|={rec['em_fund_err']:.3f} (max {rec['em_fund_err_max']:.3f})")
        ax.legend(fontsize=7, loc="lower left")

        ax = axes[row_i, 2]
        ax.plot(f_ghz, np.clip(eta, 0, 1.05) * 100.0, "b-", lw=1.7, label="True eta_OMN (%)")
        ax.plot(f_ghz, np.abs(s11) * 100.0, "r--", lw=1.3, label="True |S11| (%)")
        ax.axvspan(f_lo, f_hi, color="#fef3c7", alpha=0.45)
        ax.axhline(88.0, color="g", ls=":", lw=1.2, label="88% Ref")
        ax.set_ylim(0, 105)
        ax.set_xlabel("Frequency (GHz)")
        ax.set_ylabel("Percent (%)")
        ax.set_title(f"min eta={rec['em_eta_min_fund']*100:.1f}% | sv={rec['em_max_sv']:.4f}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="lower right")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[Plot] 真实 EM 复核对比图已保存 -> {save_path}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--samples-dir", type=Path, required=True, help="候选样本的 results/samples 目录")
    parser.add_argument("--plan", type=Path, default=None, help="对应的 pixels_plan.npy（可选，用于绘图）")
    parser.add_argument("--target-csv", type=Path, default=DEFAULT_TARGET_CSV)
    parser.add_argument("--band-mode", choices=("2to3", "2to4", "raw"), default="2to3")
    parser.add_argument("--ga-summary", type=Path, default=None, help="可选：Colab 输出的 ga_summary.json，用于对比预测 vs 真值偏差")
    parser.add_argument("--export-top", type=int, default=10, help="按真实 EM 排序导出前 K 个 .s2p")
    parser.add_argument("--out-dir", type=Path, default=HERE / "signoff_em")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    s2p_dir = args.out_dir / "s2p"
    s2p_dir.mkdir(exist_ok=True)

    targets = load_clean_targets(args.target_csv, band_mode=args.band_mode)
    masks = np.load(args.plan, allow_pickle=False) if (args.plan and args.plan.exists()) else None

    ga_preds_by_sha = {}
    ga_preds_by_rank = {}
    if args.ga_summary and args.ga_summary.exists():
        gs = json.loads(args.ga_summary.read_text(encoding="utf-8"))
        for item in gs.get("top_candidates", []) + gs.get("al_candidates", []):
            if "mask_sha256" in item:
                ga_preds_by_sha[item["mask_sha256"]] = item
            if "rank" in item:
                ga_preds_by_rank[item["rank"] - 1] = item

    records = []
    masks_by_idx = {}
    s6_by_idx = {}
    freq_hz_ref = None

    for fp in sorted(args.samples_dir.glob("px_*.npz")):
        idx = int(fp.stem.split("_")[1])
        with np.load(fp, allow_pickle=False) as d:
            freq_hz = np.asarray(d["freq_hz"], dtype=np.float64)
            s6 = np.asarray(d["s6"], dtype=np.float64)
            mask_sha = str(d["mask_sha256"].item()) if "mask_sha256" in d else ""
        freq_hz_ref = freq_hz
        m = eval_true_em_metrics(freq_hz, s6, targets)
        rec = {"idx": idx, **m}
        pred_match = ga_preds_by_sha.get(mask_sha) or (ga_preds_by_rank.get(idx) if not ga_preds_by_sha else None)
        if pred_match is not None:
            rec["pred_fund_err"] = pred_match["fund_err"]
            rec["pred_eta_min"] = pred_match["eta_min_fund"]
            rec["delta_fund_err"] = abs(m["em_fund_err"] - pred_match["fund_err"])
        records.append(rec)
        s6_by_idx[idx] = s6
        if masks is not None and idx < len(masks):
            masks_by_idx[idx] = masks[idx]

    if not records:
        raise RuntimeError(f"未在 {args.samples_dir} 找到 px_*.npz")

    records.sort(key=lambda r: r["em_score"])

    # 导出真实 EM 排名前 K 的 .s2p 供 ADS 原理图 & run_hb_signoff.py 直接调用
    for rank, rec in enumerate(records[: args.export_top], 1):
        idx = rec["idx"]
        s2p_name = f"rank{rank:02d}_px_{idx:04d}.s2p"
        write_touchstone_s2p(
            s2p_dir / s2p_name,
            freq_hz_ref,
            s6_by_idx[idx],
            comment=f"EM Rank {rank}, px_{idx:04d}, fund_err={rec['em_fund_err']:.4f}, eta_min={rec['em_eta_min_fund']:.4f}",
        )
        rec["s2p_file"] = str((s2p_dir / s2p_name).resolve())

    csv_path = args.out_dir / "em_verification_summary.csv"
    fieldnames = list(records[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(records)

    plot_verification(records, masks_by_idx, s6_by_idx, freq_hz_ref, targets, args.out_dir / "em_verification_report.png")

    print(f"\n[EM Verify] 共复核 {len(records)} 组候选，Top-5 真实 Momentum 排名 ({args.band_mode}):")
    for rank, r in enumerate(records[:5], 1):
        extra = f" | Pred-EM dG={r['delta_fund_err']:.4f}" if "delta_fund_err" in r else ""
        print(
            f"  #{rank} px_{r['idx']:04d} | score={r['em_score']:.4f} | fund_err={r['em_fund_err']:.4f} "
            f"(max={r['em_fund_err_max']:.4f}) | min_eta={r['em_eta_min_fund']*100:.1f}% | sv={r['em_max_sv']:.4f}{extra}"
        )
    print(f"[Export] 已导出 Top-{min(args.export_top, len(records))} Touchstone .s2p -> {s2p_dir}")
    print(f"[CSV]    汇总表 -> {csv_path}")


if __name__ == "__main__":
    main()
