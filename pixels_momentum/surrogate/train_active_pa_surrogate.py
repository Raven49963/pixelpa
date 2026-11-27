# -*- coding: utf-8 -*-
r"""
方向 2A：训练 CG2H40010F 大信号有源晶体管代理模型 (Active PA Surrogate)。

输入：任意工作频点 f0 (2.0-4.0 GHz) + 基波/2次/3次谐波复反射系数 (G1, G2, G3)
输出：漏极面大信号输出功率 Pdel_dBm、直流功耗 Pdc_W、栅极吸收功率 Pin_W，
      并由物理守恒公式闭式导出 DE_LP、PAE_LP、Gain_P，以及接入任意有损匹配网络 (eta_OMN) 后的
      真实整机 Pout_sys、PAE_sys、DE_sys、Gain_P_sys！

训练数据：
  - Phase 1 既有 5,640 组真实 Load-Pull HB 点 (2.0/2.5/3.0/3.5/4.0 GHz)
  - 联合补盲 ~1,400 组真实 (f0, G1, G2, G3) 耦合 HB 点（含真实像素版图 EM 阻抗组合）
"""

from argparse import ArgumentParser
import csv
import glob
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


HERE = Path(__file__).resolve().parent
PIXELS_ROOT = HERE.parent
DEFAULT_LP_ROOT = PIXELS_ROOT.parent.parent / "work" / "sim" / "loadpull"


def build_active_features_torch(
    freq_ghz: torch.Tensor,
    g1_re: torch.Tensor,
    g1_im: torch.Tensor,
    g2_re: torch.Tensor,
    g2_im: torch.Tensor,
    g3_re: torch.Tensor,
    g3_im: torch.Tensor,
) -> torch.Tensor:
    """将 (f0_GHz, G1, G2, G3) 映射为 13 维有界平滑物理特征（含基波-二次谐波相对相位耦合项）。"""
    f_norm = (freq_ghz - 3.0)
    g1_mag2 = g1_re**2 + g1_im**2
    g1_mag = torch.sqrt(g1_mag2 + 1e-8)
    g2_mag = torch.sqrt(g2_re**2 + g2_im**2 + 1e-8)
    g3_mag = torch.sqrt(g3_re**2 + g3_im**2 + 1e-8)
    # 基波与 2 次谐波复数内积/叉积，显式编码 Class-F/J 谐波相位对齐
    c12 = g1_re * g2_re + g1_im * g2_im
    s12 = g1_re * g2_im - g1_im * g2_re
    return torch.stack(
        [f_norm, g1_re, g1_im, g1_mag, g1_mag2, g2_re, g2_im, g2_mag, g3_re, g3_im, g3_mag, c12, s12],
        dim=-1,
    )


def build_active_features_np(df_dict: dict) -> np.ndarray:
    t = build_active_features_torch(
        torch.from_numpy(df_dict["freq_ghz"].astype(np.float32)),
        torch.from_numpy(df_dict["G1_re"].astype(np.float32)),
        torch.from_numpy(df_dict["G1_im"].astype(np.float32)),
        torch.from_numpy(df_dict["G2_re"].astype(np.float32)),
        torch.from_numpy(df_dict["G2_im"].astype(np.float32)),
        torch.from_numpy(df_dict["G3_re"].astype(np.float32)),
        torch.from_numpy(df_dict["G3_im"].astype(np.float32)),
    )
    return t.numpy()


class ResMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.05):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.ln1 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.ln1(self.fc1(x)))
        h = self.drop(h)
        h = self.ln2(self.fc2(h))
        return F.silu(x + h)


class ActivePASurrogate(nn.Module):
    """
    CG2H40010F 大信号有源代理模型：
      输入 13 维物理特征 -> 预测 [Pdel_dBm, Pdc_W, Pin_W]，
      物理硬边界保证 Pdc_W > 1.0 W、Pin_W > 0.05 W，杜绝非物理除零或负功耗。
    """

    def __init__(self, in_dim: int = 13, hidden: int = 256, n_blocks: int = 4, dropout: float = 0.05):
        super().__init__()
        self.in_dim = in_dim
        self.hidden = hidden
        self.n_blocks = n_blocks
        self.dropout = dropout

        self.register_buffer("x_mean", torch.zeros(1, in_dim))
        self.register_buffer("x_std", torch.ones(1, in_dim))

        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(*[ResMLPBlock(hidden, dropout=dropout) for _ in range(n_blocks)])
        self.head = nn.Linear(hidden, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = (x - self.x_mean) / torch.clamp(self.x_std, min=1e-4)
        h = self.blocks(self.stem(xn))
        raw = self.head(h)
        pdel_dbm = 38.0 + 10.0 * raw[..., 0]
        pdc_w = F.softplus(raw[..., 1] + 2.5) * 5.0 + 1.0
        pin_w = F.softplus(raw[..., 2] + 0.5) * 0.5 + 0.05
        return torch.stack([pdel_dbm, pdc_w, pin_w], dim=-1)


def derive_pa_metrics(pred_3: torch.Tensor, eta_omn: torch.Tensor = None):
    """
    从 [Pdel_dBm, Pdc_W, Pin_W] 闭式推导真实 PA 性能指标。
    当传入 eta_omn (像素匹配网络功率传输效率 |S21|^2 / (1-|S11|^2)) 时，
    精确给出经过有损 OMN 后到达 50 Ohm 负载端的整机 Pout, PAE, DE, Gain_P！
    """
    pdel_dbm = pred_3[..., 0]
    pdc_w = pred_3[..., 1]
    pin_w = pred_3[..., 2]
    pdel_w = torch.pow(10.0, (pdel_dbm - 30.0) / 10.0)
    if eta_omn is not None:
        pout_w = pdel_w * torch.clamp(eta_omn, min=1e-4, max=1.0)
    else:
        pout_w = pdel_w
    pout_dbm = 10.0 * torch.log10(torch.clamp(pout_w, min=1e-9)) + 30.0
    de_pct = 100.0 * pout_w / torch.clamp(pdc_w, min=0.5)
    pae_pct = 100.0 * (pout_w - pin_w) / torch.clamp(pdc_w, min=0.5)
    gain_p_db = 10.0 * torch.log10(torch.clamp(pout_w, min=1e-9) / torch.clamp(pin_w, min=1e-6))
    return {
        "Pout_dBm": pout_dbm,
        "PAE_pct": pae_pct,
        "DE_pct": de_pct,
        "Gain_P_dB": gain_p_db,
        "Pdc_W": pdc_w,
        "Pin_W": pin_w,
    }


def load_all_active_csvs(lp_root: Path, joint_csv: Path = None):
    files = sorted(glob.glob(str(lp_root / "*" / "points.csv")))
    if joint_csv is not None and joint_csv.exists():
        files.append(str(joint_csv))
    if not files:
        raise FileNotFoundError(f"未在 {lp_root} 找到 Load-Pull points.csv")

    cols = ["Freq_Hz", "G1_re", "G1_im", "G2_re", "G2_im", "G3_re", "G3_im", "Pdel_dBm", "Pdc", "P_In_Watts", "PAE", "Stage"]
    buf = {c: [] for c in cols}
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    pdc = float(r["Pdc"])
                    pin = float(r["P_In_Watts"])
                    pdel_dbm = float(r["Pdel_dBm"])
                    pae = float(r["PAE"])
                except (ValueError, KeyError):
                    continue
                if not (np.isfinite(pdc) and np.isfinite(pin) and np.isfinite(pdel_dbm) and np.isfinite(pae)):
                    continue
                if pdc <= 0.5 or pin <= 0.05 or pdel_dbm < 15.0 or pdel_dbm > 46.0:
                    continue
                for c in cols:
                    buf[c].append(r[c] if c == "Stage" else float(r[c]))

    out = {c: np.array(buf[c], dtype=object if c == "Stage" else np.float64) for c in cols}
    out["freq_ghz"] = out["Freq_Hz"] / 1e9
    print(f"[Load] 共载入 {len(out['Freq_Hz'])} 组有效 CG2H40010F 大信号 HB 点（来源 {len(files)} 个 CSV）", flush=True)
    return out


def train_member(
    m_id: int,
    seed: int,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    w_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    x_mean: torch.Tensor,
    x_std: torch.Tensor,
    args,
    device: torch.device,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ActivePASurrogate(in_dim=x_tr.shape[-1], hidden=args.hidden, n_blocks=args.blocks, dropout=args.dropout).to(device)
    model.x_mean.copy_(x_mean)
    model.x_std.copy_(x_std)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)

    n_tr = len(x_tr)
    bs = args.batch_size
    gen = torch.Generator(device=device).manual_seed(seed)
    best_score = float("inf")
    best_state = None
    bad = 0

    def compute_loss(pred, target, sw):
        l_pdel = F.smooth_l1_loss(pred[:, 0], target[:, 0], beta=0.25, reduction="none")
        l_pdc = F.smooth_l1_loss(pred[:, 1], target[:, 1], beta=0.25, reduction="none")
        l_pin = F.smooth_l1_loss(pred[:, 2], target[:, 2], beta=0.02, reduction="none")
        m_p = derive_pa_metrics(pred)
        m_t = derive_pa_metrics(target)
        l_pae = F.smooth_l1_loss(m_p["PAE_pct"], m_t["PAE_pct"], beta=0.8, reduction="none")
        l_de = F.smooth_l1_loss(m_p["DE_pct"], m_t["DE_pct"], beta=0.8, reduction="none")
        return ((1.5 * l_pdel + 0.5 * l_pdc + 3.0 * l_pin + 0.20 * l_pae + 0.12 * l_de) * sw).mean()

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen, device=device)
        for st in range(0, n_tr, bs):
            idx = perm[st:st + bs]
            opt.zero_grad(set_to_none=True)
            loss = compute_loss(model(x_tr[idx]), y_tr[idx], w_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vp = model(x_va)
            mp = derive_pa_metrics(vp)
            mt = derive_pa_metrics(y_va)
            pae_mae = float(torch.mean(torch.abs(mp["PAE_pct"] - mt["PAE_pct"])).item())
            pout_mae = float(torch.mean(torch.abs(mp["Pout_dBm"] - mt["Pout_dBm"])).item())
            score = pae_mae + 4.0 * pout_mae

        if score < best_score - 1e-4:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1

        if ep == 1 or ep % 60 == 0 or ep == args.epochs:
            print(f"  [Active M{m_id} Ep {ep:03d}/{args.epochs}] Val PAE_MAE={pae_mae:.3f}% | Pout_MAE={pout_mae:.4f} dB ({time.time()-t0:.1f}s)", flush=True)
        if bad >= args.patience:
            print(f"  [Active M{m_id}] Early stop at ep {ep} (best={best_score:.3f}, {time.time()-t0:.1f}s)", flush=True)
            break

    model.load_state_dict(best_state)
    return model


def validate_against_real_hb_s2p(models, s2p_dir: Path, hb_csv: Path, device: torch.device):
    """用真实 Round 1 ADS HB 签核结果直接交叉验证：Active Surrogate + 真实 .s2p 能否准确预测整机 PAE/Pout！"""
    if not s2p_dir.exists() or not hb_csv.exists():
        return None
    hb_rows = {}
    with open(hb_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            hb_rows[r["candidate"]] = {k: float(v) for k, v in r.items() if k not in ("candidate", "band_ghz", "uncond_stable")}

    freqs_eval = np.linspace(2.0, 3.0, 9)  # 与 run_hb_signoff.py 0.125 GHz 步进完全一致
    comparisons = []
    for s2p in sorted(s2p_dir.glob("*.s2p")):
        name = s2p.stem
        if name not in hb_rows:
            continue
        f_list, s11_list, s21_list = [], [], []
        for line in s2p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith(("!", "#")):
                continue
            parts = line.split()
            if len(parts) >= 9:
                f_list.append(float(parts[0]))
                s11_list.append(complex(float(parts[1]), float(parts[2])))
                s21_list.append(complex(float(parts[3]), float(parts[4])))
        f_arr = np.array(f_list)
        s11_arr = np.array(s11_list)
        s21_arr = np.array(s21_list)

        def ic(arr, f_t):
            return np.interp(f_t, f_arr, arr.real) + 1j * np.interp(f_t, f_arr, arr.imag)

        g1 = ic(s11_arr, freqs_eval)
        g2 = ic(s11_arr, 2.0 * freqs_eval)
        g3 = ic(s11_arr, 3.0 * freqs_eval)
        s21_f = ic(s21_arr, freqs_eval)
        eta = (np.abs(s21_f) ** 2) / np.maximum(1.0 - np.abs(g1) ** 2, 1e-4)

        feats = build_active_features_torch(
            torch.tensor(freqs_eval, dtype=torch.float32, device=device),
            torch.tensor(g1.real, dtype=torch.float32, device=device),
            torch.tensor(g1.imag, dtype=torch.float32, device=device),
            torch.tensor(g2.real, dtype=torch.float32, device=device),
            torch.tensor(g2.imag, dtype=torch.float32, device=device),
            torch.tensor(g3.real, dtype=torch.float32, device=device),
            torch.tensor(g3.imag, dtype=torch.float32, device=device),
        )
        eta_t = torch.tensor(eta, dtype=torch.float32, device=device)
        with torch.no_grad():
            preds = torch.stack([m(feats) for m in models], dim=0).mean(dim=0)
            m_sys = derive_pa_metrics(preds, eta_omn=eta_t)

        pae_pred = m_sys["PAE_pct"].cpu().numpy()
        pout_pred = m_sys["Pout_dBm"].cpu().numpy()
        real = hb_rows[name]
        comparisons.append({
            "candidate": name,
            "pred_avg_PAE": float(np.mean(pae_pred)),
            "real_avg_PAE": real["avg_PAE_pct"],
            "pred_min_PAE": float(np.min(pae_pred)),
            "real_min_PAE": real["min_PAE_pct"],
            "pred_min_Pout": float(np.min(pout_pred)),
            "real_min_Pout": real["min_Pout_dBm"],
        })
    return comparisons


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--lp-root", type=Path, default=DEFAULT_LP_ROOT)
    parser.add_argument("--joint-csv", type=Path, default=HERE / "active_surrogate" / "joint_hb_points.csv")
    parser.add_argument("--out", type=Path, default=HERE / "active_surrogate" / "active_pa_surrogate.pt")
    parser.add_argument("--ensemble", type=int, default=3)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=55)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    data = load_all_active_csvs(args.lp_root, args.joint_csv)
    X = build_active_features_np(data)
    Y = np.stack([data["Pdel_dBm"], data["Pdc"], data["P_In_Watts"]], axis=-1).astype(np.float32)
    stages = data["Stage"]
    is_joint = np.array([s in ("em_pixel_joint", "lhs_joint") for s in stages], dtype=bool)

    # 按 Stage 分层切分 Train / Val / Test (80 / 10 / 10)
    rng = np.random.default_rng(args.seed)
    tr_idx, va_idx, te_idx = [], [], []
    for st in sorted(set(stages)):
        idxs = np.where(stages == st)[0]
        rng.shuffle(idxs)
        n_te = max(1, int(round(len(idxs) * 0.10)))
        n_va = max(1, int(round(len(idxs) * 0.10)))
        te_idx.extend(idxs[:n_te])
        va_idx.extend(idxs[n_te:n_te + n_va])
        tr_idx.extend(idxs[n_te + n_va:])
    tr_idx, va_idx, te_idx = np.array(tr_idx), np.array(va_idx), np.array(te_idx)

    # 给予联合谐波耦合点 2.0 权重
    w_tr_np = np.where(is_joint[tr_idx], 2.0, 1.0).astype(np.float32)
    print(f"[Split] Train={len(tr_idx)} (joint={int(is_joint[tr_idx].sum())}) | Val={len(va_idx)} | Test={len(te_idx)} (joint={int(is_joint[te_idx].sum())})", flush=True)

    x_tr = torch.from_numpy(X[tr_idx]).to(device)
    y_tr = torch.from_numpy(Y[tr_idx]).to(device)
    w_tr = torch.from_numpy(w_tr_np).to(device)
    x_va = torch.from_numpy(X[va_idx]).to(device)
    y_va = torch.from_numpy(Y[va_idx]).to(device)
    x_te = torch.from_numpy(X[te_idx]).to(device)
    y_te = torch.from_numpy(Y[te_idx]).to(device)

    x_mean = x_tr.mean(dim=0, keepdim=True)
    x_std = torch.clamp(x_tr.std(dim=0, keepdim=True), min=1e-4)

    models = []
    for m_id in range(args.ensemble):
        models.append(
            train_member(m_id, args.seed + m_id * 101, x_tr, y_tr, w_tr, x_va, y_va, x_mean, x_std, args, device)
        )

    with torch.no_grad():
        preds_stack = torch.stack([m(x_te) for m in models], dim=0)
        pred_mean = preds_stack.mean(dim=0)
        mp = derive_pa_metrics(pred_mean)
        mt = derive_pa_metrics(y_te)

    def eval_subset(mask_np):
        mask = torch.from_numpy(mask_np).to(device)
        return {
            "n": int(mask_np.sum()),
            "PAE_mae_pct": float(torch.mean(torch.abs(mp["PAE_pct"][mask] - mt["PAE_pct"][mask])).item()),
            "PAE_rmse_pct": float(torch.sqrt(torch.mean((mp["PAE_pct"][mask] - mt["PAE_pct"][mask])**2)).item()),
            "DE_mae_pct": float(torch.mean(torch.abs(mp["DE_pct"][mask] - mt["DE_pct"][mask])).item()),
            "Pout_mae_dB": float(torch.mean(torch.abs(mp["Pout_dBm"][mask] - mt["Pout_dBm"][mask])).item()),
            "Gain_mae_dB": float(torch.mean(torch.abs(mp["Gain_P_dB"][mask] - mt["Gain_P_dB"][mask])).item()),
        }

    all_m = eval_subset(np.ones(len(te_idx), dtype=bool))
    joint_te_mask = is_joint[te_idx]
    joint_m = eval_subset(joint_te_mask) if joint_te_mask.any() else {}
    em_te_mask = np.array([stages[i] == "em_pixel_joint" for i in te_idx], dtype=bool)
    em_m = eval_subset(em_te_mask) if em_te_mask.any() else {}

    metrics = {"all_test": all_m, "joint_test": joint_m, "em_pixel_joint_test": em_m}

    # 直接交叉验证 Round 1 真实 ADS HB 签核结果！
    s2p_check = validate_against_real_hb_s2p(
        models, HERE / "signoff_em" / "s2p", HERE / "signoff_hb" / "hb_signoff_summary.csv", device
    )
    if s2p_check:
        metrics["round1_real_hb_crosscheck"] = s2p_check

    print("\n================ Active CG2H40010F PA 代理模型测试报告 ================")
    for k, sub in [("All Test", all_m), ("Joint Test", joint_m), ("EM-Pixel Joint", em_m)]:
        if sub:
            print(
                f"  {k:15s} (n={sub['n']:4d}): PAE_MAE={sub['PAE_mae_pct']:.3f}% (RMSE={sub['PAE_rmse_pct']:.3f}%) | "
                f"DE_MAE={sub['DE_mae_pct']:.3f}% | Pout_MAE={sub['Pout_mae_dB']:.4f} dB | Gain_MAE={sub['Gain_mae_dB']:.4f} dB"
            )
    if s2p_check:
        print("\n  [真实 Round 1 ADS HB 交叉验证 (Active Surrogate + Real .s2p vs Real ADS HB)]")
        for c in s2p_check:
            print(
                f"    {c['candidate']:16s}: avg_PAE pred={c['pred_avg_PAE']:.1f}% vs real={c['real_avg_PAE']:.1f}% "
                f"(err={c['pred_avg_PAE']-c['real_avg_PAE']:+.2f}%) | "
                f"min_PAE pred={c['pred_min_PAE']:.1f}% vs real={c['real_min_PAE']:.1f}% | "
                f"min_Pout pred={c['pred_min_Pout']:.2f} vs real={c['real_min_Pout']:.2f} dBm"
            )
    print("========================================================================", flush=True)

    payload = {
        "in_dim": int(X.shape[-1]),
        "hidden": int(args.hidden),
        "n_blocks": int(args.blocks),
        "dropout": float(args.dropout),
        "pavs_dbm": 32.0,
        "models_state_dict": [{k: v.cpu() for k, v in m.state_dict().items()} for m in models],
        "metrics": metrics,
    }
    torch.save(payload, args.out)
    args.out.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    # 绘散点拟合图
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=140)
    for ax, key, unit in [
        (axes[0], "PAE_pct", "%"),
        (axes[1], "Pout_dBm", "dBm"),
        (axes[2], "Gain_P_dB", "dB"),
    ]:
        yt = mt[key].cpu().numpy()
        yp = mp[key].cpu().numpy()
        ax.scatter(yt[~joint_te_mask], yp[~joint_te_mask], s=8, alpha=0.4, c="#2563eb", label="Load-Pull Test")
        if joint_te_mask.any():
            ax.scatter(yt[joint_te_mask], yp[joint_te_mask], s=14, alpha=0.75, c="#dc2626", label="Joint Pixel/LHS Test")
        lo, hi = min(yt.min(), yp.min()), max(yt.max(), yp.max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.2)
        mae = np.mean(np.abs(yt - yp))
        ax.set_title(f"{key} (Test MAE={mae:.3f} {unit})")
        ax.set_xlabel(f"True ADS HB ({unit})")
        ax.set_ylabel(f"Active Surrogate ({unit})")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plot_path = args.out.with_name("active_pa_eval.png")
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"[Save] Active PA 代理已保存 -> {args.out} & {plot_path}", flush=True)


if __name__ == "__main__":
    main()
