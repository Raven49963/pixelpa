# -*- coding: utf-8 -*-
r"""
方向 1（整机优化）：训练完整二端口 CG2H40010F 有源晶体管代理模型 (Full-PA Active Surrogate)。

输入 (19 维平滑物理特征)：
  (f0_GHz, Pavs_gate_dBm, Gs1, Gs2, Gl1, Gl2, Gl3) + 幅值与基波-二次谐波相对相位耦合项
输出 (5 维物理量)：
  [Pdel_dBm, Pdc_W, Pin_W, Gin_re, Gin_im]
  其中 Gamma_in = Gin_re + j*Gin_im 为晶体管+稳定网的大信号输入反射系数！
  接入任意有损被动输入匹配网络 S^(IMN) 与输出匹配网络 S^(OMN) 后，可按精确二端口微波网络公式闭式导出：
    - 整机真实大信号输入回损 |S11_PA| (dB)
    - 整机换能增益 Gain_T (dB) 与工作增益 Gain_P (dB)
    - 整机真实输出功率 Pout_PA (dBm)、PAE_PA (%)、PAE_avs (%)、DE_PA (%)
"""

from argparse import ArgumentParser
import csv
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

from train_active_pa_surrogate import ResMLPBlock


HERE = Path(__file__).resolve().parent


def build_full_pa_features_torch(
    freq_ghz: torch.Tensor,
    pavs_dbm: torch.Tensor,
    gs1_r: torch.Tensor, gs1_i: torch.Tensor,
    gs2_r: torch.Tensor, gs2_i: torch.Tensor,
    gl1_r: torch.Tensor, gl1_i: torch.Tensor,
    gl2_r: torch.Tensor, gl2_i: torch.Tensor,
    gl3_r: torch.Tensor, gl3_i: torch.Tensor,
) -> torch.Tensor:
    f_n = freq_ghz - 2.5
    p_n = (pavs_dbm - 29.0) / 4.0
    gs1_m = torch.sqrt(gs1_r**2 + gs1_i**2 + 1e-8)
    gs2_m = torch.sqrt(gs2_r**2 + gs2_i**2 + 1e-8)
    gl1_m2 = gl1_r**2 + gl1_i**2
    gl1_m = torch.sqrt(gl1_m2 + 1e-8)
    gl2_m = torch.sqrt(gl2_r**2 + gl2_i**2 + 1e-8)
    gl3_m = torch.sqrt(gl3_r**2 + gl3_i**2 + 1e-8)
    c12 = gl1_r * gl2_r + gl1_i * gl2_i
    s12 = gl1_r * gl2_i - gl1_i * gl2_r
    return torch.stack([
        f_n, p_n,
        gs1_r, gs1_i, gs1_m,
        gs2_r, gs2_i, gs2_m,
        gl1_r, gl1_i, gl1_m, gl1_m2,
        gl2_r, gl2_i, gl2_m,
        gl3_r, gl3_i, gl3_m,
        c12, s12,
    ], dim=-1)


class FullPAActiveSurrogate(nn.Module):
    def __init__(self, in_dim: int = 20, hidden: int = 320, n_blocks: int = 4, dropout: float = 0.05):
        super().__init__()
        self.in_dim = in_dim
        self.hidden = hidden
        self.n_blocks = n_blocks
        self.dropout = dropout
        self.register_buffer("x_mean", torch.zeros(1, in_dim))
        self.register_buffer("x_std", torch.ones(1, in_dim))
        self.stem = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.blocks = nn.Sequential(*[ResMLPBlock(hidden, dropout=dropout) for _ in range(n_blocks)])
        self.head = nn.Linear(hidden, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = (x - self.x_mean) / torch.clamp(self.x_std, min=1e-4)
        raw = self.head(self.blocks(self.stem(xn)))
        pdel_dbm = 38.0 + 10.0 * raw[..., 0]
        pdc_w = F.softplus(raw[..., 1] + 2.5) * 5.0 + 1.0
        pin_w = F.softplus(raw[..., 2] + 0.3) * 0.5 + 0.01
        # 平滑双曲正切映射大信号输入反射系数（杜绝单位圆径向梯度归零死区！）
        gin_r = 0.98 * torch.tanh(0.5 * raw[..., 3] - 1.0)
        gin_i = 0.98 * torch.tanh(0.5 * raw[..., 4])
        return torch.stack([pdel_dbm, pdc_w, pin_w, gin_r, gin_i], dim=-1)


def derive_complete_pa_metrics(
    pred5: torch.Tensor,
    pavs_gen_dbm: torch.Tensor,
    s_imn_c: torch.Tensor = None,
    eta_omn: torch.Tensor = None,
):
    """
    精确串联被动有损 IMN 与 OMN，计算整机全部指标：
      - 若 s_imn_c=(..., 3) 给出 (S11^I, S21^I, S22^I) 复数张量，精确导出整机输入反射 Gamma_in_PA、
        输入回损 RL_dB = 20*log10|Gamma_in_PA|、进入 IMN 的真实输入功率 Pin_PA。
    """
    pdel_dbm = pred5[..., 0]
    pdc_w = pred5[..., 1]
    pin_dut_w = pred5[..., 2]
    gin_dut = torch.complex(pred5[..., 3], pred5[..., 4])

    pdel_w = torch.pow(10.0, (pdel_dbm - 30.0) / 10.0)
    pout_w = pdel_w * torch.clamp(eta_omn, min=1e-4, max=1.0) if eta_omn is not None else pdel_w
    pout_dbm = 10.0 * torch.log10(torch.clamp(pout_w, min=1e-9)) + 30.0
    pavs_gen_w = torch.pow(10.0, (pavs_gen_dbm - 30.0) / 10.0)

    if s_imn_c is not None:
        s11_i, s21_i, s22_i = s_imn_c[..., 0], s_imn_c[..., 1], s_imn_c[..., 2]
        denom = 1.0 - s22_i * gin_dut
        denom = torch.where(torch.abs(denom) > 1e-4, denom, denom + 1e-4)
        gamma_in_pa = s11_i + (s21_i * s21_i * gin_dut) / denom
        gamma_in_mag = torch.clamp(torch.abs(gamma_in_pa), min=1e-5, max=0.999)
        s11_pa_db = 20.0 * torch.log10(gamma_in_mag)
        pin_pa_w = pavs_gen_w * torch.clamp(1.0 - gamma_in_mag**2, min=1e-4)
    else:
        gamma_in_mag = torch.clamp(torch.abs(gin_dut), min=1e-5, max=0.999)
        s11_pa_db = 20.0 * torch.log10(gamma_in_mag)
        pin_pa_w = pin_dut_w

    de_pct = 100.0 * pout_w / torch.clamp(pdc_w, min=0.5)
    pae_pct = 100.0 * (pout_w - pin_pa_w) / torch.clamp(pdc_w, min=0.5)
    pae_avs_pct = 100.0 * (pout_w - pavs_gen_w) / torch.clamp(pdc_w, min=0.5)
    gain_t_db = pout_dbm - pavs_gen_dbm
    gain_p_db = 10.0 * torch.log10(torch.clamp(pout_w, min=1e-9) / torch.clamp(pin_pa_w, min=1e-6))
    return {
        "Pout_dBm": pout_dbm,
        "PAE_pct": pae_pct,
        "PAE_avs_pct": pae_avs_pct,
        "DE_pct": de_pct,
        "Gain_T_dB": gain_t_db,
        "Gain_P_dB": gain_p_db,
        "S11_PA_dB": s11_pa_db,
        "Gamma_in_mag": gamma_in_mag,
        "Pdc_W": pdc_w,
        "Pin_PA_W": pin_pa_w,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=HERE / "full_pa" / "full_pa_hb_points.csv")
    parser.add_argument("--out", type=Path, default=HERE / "full_pa" / "full_pa_active_surrogate.pt")
    parser.add_argument("--ensemble", type=int, default=3)
    parser.add_argument("--hidden", type=int, default=320)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.8e-3)
    parser.add_argument("--patience", type=int, default=55)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cols = [
        "Freq_Hz", "Pavs_dBm", "Gs1_re", "Gs1_im", "Gs2_re", "Gs2_im",
        "Gl1_re", "Gl1_im", "Gl2_re", "Gl2_im", "Gl3_re", "Gl3_im",
        "Pdel_dBm", "Pdc_W", "Pin_W", "Gin_re", "Gin_im",
    ]
    buf = {c: [] for c in cols}
    with open(args.csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            vals = [float(r[c]) for c in cols]
            if all(np.isfinite(vals)):
                for c, v in zip(cols, vals):
                    buf[c].append(v)
    arr = {c: np.array(buf[c], dtype=np.float32) for c in cols}
    n = len(arr["Freq_Hz"])
    print(f"[FullPA-Load] 载入 {n} 组完整二端口 Source+Load-Pull HB 点 ({device})", flush=True)

    X_t = build_full_pa_features_torch(
        torch.from_numpy(arr["Freq_Hz"] / 1e9),
        torch.from_numpy(arr["Pavs_dBm"]),
        torch.from_numpy(arr["Gs1_re"]), torch.from_numpy(arr["Gs1_im"]),
        torch.from_numpy(arr["Gs2_re"]), torch.from_numpy(arr["Gs2_im"]),
        torch.from_numpy(arr["Gl1_re"]), torch.from_numpy(arr["Gl1_im"]),
        torch.from_numpy(arr["Gl2_re"]), torch.from_numpy(arr["Gl2_im"]),
        torch.from_numpy(arr["Gl3_re"]), torch.from_numpy(arr["Gl3_im"]),
    )
    Y_t = torch.from_numpy(np.stack([arr["Pdel_dBm"], arr["Pdc_W"], arr["Pin_W"], arr["Gin_re"], arr["Gin_im"]], axis=-1))
    P_t = torch.from_numpy(arr["Pavs_dBm"])

    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(n)
    n_te = max(1, int(round(n * 0.10)))
    n_va = max(1, int(round(n * 0.10)))
    te_i, va_i, tr_i = idx[:n_te], idx[n_te:n_te + n_va], idx[n_te + n_va:]

    x_tr, y_tr, p_tr = X_t[tr_i].to(device), Y_t[tr_i].to(device), P_t[tr_i].to(device)
    x_va, y_va, p_va = X_t[va_i].to(device), Y_t[va_i].to(device), P_t[va_i].to(device)
    x_te, y_te, p_te = X_t[te_i].to(device), Y_t[te_i].to(device), P_t[te_i].to(device)
    x_mean = x_tr.mean(dim=0, keepdim=True)
    x_std = torch.clamp(x_tr.std(dim=0, keepdim=True), min=1e-4)

    def loss_fn(pred, target, pavs):
        l_pdel = F.smooth_l1_loss(pred[:, 0], target[:, 0], beta=0.25)
        l_pdc = F.smooth_l1_loss(pred[:, 1], target[:, 1], beta=0.25)
        l_pin = F.smooth_l1_loss(pred[:, 2], target[:, 2], beta=0.02)
        l_gin = F.smooth_l1_loss(pred[:, 3:5], target[:, 3:5], beta=0.03)
        mp = derive_complete_pa_metrics(pred, pavs)
        mt = derive_complete_pa_metrics(target, pavs)
        l_pae = F.smooth_l1_loss(mp["PAE_pct"], mt["PAE_pct"], beta=0.8)
        return 1.5 * l_pdel + 0.5 * l_pdc + 3.0 * l_pin + 4.0 * l_gin + 0.20 * l_pae

    models = []
    for m_id in range(args.ensemble):
        seed_m = args.seed + m_id * 101
        torch.manual_seed(seed_m)
        model = FullPAActiveSurrogate(in_dim=X_t.shape[-1], hidden=args.hidden, n_blocks=args.blocks).to(device)
        model.x_mean.copy_(x_mean)
        model.x_std.copy_(x_std)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)
        gen = torch.Generator(device=device).manual_seed(seed_m)
        best_sc, best_sd, bad = float("inf"), None, 0
        t0 = time.time()
        for ep in range(1, args.epochs + 1):
            model.train()
            perm = torch.randperm(len(x_tr), generator=gen, device=device)
            for st in range(0, len(x_tr), args.batch_size):
                b = perm[st:st + args.batch_size]
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(x_tr[b]), y_tr[b], p_tr[b])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                vp = model(x_va)
                mp = derive_complete_pa_metrics(vp, p_va)
                mt = derive_complete_pa_metrics(y_va, p_va)
                pae_e = float(torch.mean(torch.abs(mp["PAE_pct"] - mt["PAE_pct"])).item())
                pout_e = float(torch.mean(torch.abs(mp["Pout_dBm"] - mt["Pout_dBm"])).item())
                gin_e = float(torch.mean(torch.sqrt((vp[:, 3] - y_va[:, 3])**2 + (vp[:, 4] - y_va[:, 4])**2)).item())
                sc = pae_e + 4.0 * pout_e + 15.0 * gin_e
            if sc < best_sc - 1e-4:
                best_sc = sc
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
            if ep == 1 or ep % 80 == 0 or ep == args.epochs:
                print(f"  [FullPA M{m_id} Ep {ep:03d}] PAE_MAE={pae_e:.3f}% | Pout_MAE={pout_e:.4f}dB | Gin_MAE={gin_e:.4f} ({time.time()-t0:.1f}s)", flush=True)
            if bad >= args.patience:
                print(f"  [FullPA M{m_id}] Early stop at ep {ep} ({time.time()-t0:.1f}s)", flush=True)
                break
        model.load_state_dict(best_sd)
        model.eval()
        models.append(model)

    with torch.no_grad():
        pred_te = torch.stack([m(x_te) for m in models], dim=0).mean(dim=0)
        mp = derive_complete_pa_metrics(pred_te, p_te)
        mt = derive_complete_pa_metrics(y_te, p_te)
        gin_vec_mae = float(torch.mean(torch.sqrt((pred_te[:, 3] - y_te[:, 3])**2 + (pred_te[:, 4] - y_te[:, 4])**2)).item())
        metrics = {
            "test_n": int(len(te_i)),
            "PAE_mae_pct": float(torch.mean(torch.abs(mp["PAE_pct"] - mt["PAE_pct"])).item()),
            "DE_mae_pct": float(torch.mean(torch.abs(mp["DE_pct"] - mt["DE_pct"])).item()),
            "Pout_mae_dB": float(torch.mean(torch.abs(mp["Pout_dBm"] - mt["Pout_dBm"])).item()),
            "Gain_T_mae_dB": float(torch.mean(torch.abs(mp["Gain_T_dB"] - mt["Gain_T_dB"])).item()),
            "Gamma_in_vec_mae": gin_vec_mae,
        }

    print("\n================ 完整二端口 CG2H40010F 有源代理测试报告 ================")
    for k, v in metrics.items():
        print(f"  {k:22s}: {v:.5f}" if isinstance(v, float) else f"  {k:22s}: {v}")
    print("========================================================================", flush=True)

    torch.save({
        "in_dim": int(X_t.shape[-1]),
        "hidden": int(args.hidden),
        "n_blocks": int(args.blocks),
        "models_state_dict": [{k: v.cpu() for k, v in m.state_dict().items()} for m in models],
        "metrics": metrics,
    }, args.out)
    args.out.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=140)
    for ax, (yt, yp, title) in zip(axes, [
        (mt["PAE_pct"].cpu().numpy(), mp["PAE_pct"].cpu().numpy(), f"PAE (MAE={metrics['PAE_mae_pct']:.3f}%)"),
        (mt["Pout_dBm"].cpu().numpy(), mp["Pout_dBm"].cpu().numpy(), f"Pout (MAE={metrics['Pout_mae_dB']:.4f} dB)"),
        (y_te[:, 3].cpu().numpy(), pred_te[:, 3].cpu().numpy(), f"Re(Gamma_in) (VecMAE={gin_vec_mae:.4f})"),
    ]):
        ax.scatter(yt, yp, s=10, alpha=0.5, c="#2563eb")
        lo, hi = min(yt.min(), yp.min()), max(yt.max(), yp.max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.2)
        ax.set_title(title)
        ax.set_xlabel("True ADS HB")
        ax.set_ylabel("Full-PA Surrogate")
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.out.with_name("full_pa_active_eval.png"), dpi=150)
    plt.close(fig)
    print(f"[Save] 完整二端口有源代理已保存 -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
