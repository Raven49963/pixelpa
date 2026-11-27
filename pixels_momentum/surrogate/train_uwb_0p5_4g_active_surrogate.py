# -*- coding: utf-8 -*-
r"""
训练 Sub-6G 超宽带 (0.50 - 4.20 GHz, 3 倍频程) 完整二端口 CG2H40010F 有源晶体管代理模型。

架构升级：
  - 输入加入 `log(freq_ghz)` 与 `1/freq_ghz` 对数/反比频率物理特征（精准捕获 0.5-4.2 GHz 6 dB/oct 增益滚降与 Cgs/Cds 容抗规律），共 22 维特征；
  - 3 成员 ResMLP (hidden=384, blocks=5) Deep Ensemble + 余弦退火 + 分频段 (0.5-1.5 / 1.5-3.0 / 3.0-4.2 GHz) 盲测集精确验收！
"""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_active_pa_surrogate import ResMLPBlock
from train_full_pa_surrogate import derive_complete_pa_metrics


HERE = Path(__file__).resolve().parent


def build_uwb_pa_features_torch(
    freq_ghz: torch.Tensor,
    pavs_dbm: torch.Tensor,
    gs1_r: torch.Tensor, gs1_i: torch.Tensor,
    gs2_r: torch.Tensor, gs2_i: torch.Tensor,
    gl1_r: torch.Tensor, gl1_i: torch.Tensor,
    gl2_r: torch.Tensor, gl2_i: torch.Tensor,
    gl3_r: torch.Tensor, gl3_i: torch.Tensor,
) -> torch.Tensor:
    f_c = torch.clamp(freq_ghz, min=0.2)
    f_lin = (f_c - 2.2) / 1.5
    f_log = torch.log(f_c / 1.5)
    f_inv = 1.0 / (f_c + 0.5)
    p_n = (pavs_dbm - 26.0) / 5.0
    gs1_m = torch.sqrt(gs1_r**2 + gs1_i**2 + 1e-8)
    gs2_m = torch.sqrt(gs2_r**2 + gs2_i**2 + 1e-8)
    gl1_m2 = gl1_r**2 + gl1_i**2
    gl1_m = torch.sqrt(gl1_m2 + 1e-8)
    gl2_m = torch.sqrt(gl2_r**2 + gl2_i**2 + 1e-8)
    gl3_m = torch.sqrt(gl3_r**2 + gl3_i**2 + 1e-8)
    c12 = gl1_r * gl2_r + gl1_i * gl2_i
    s12 = gl1_r * gl2_i - gl1_i * gl2_r
    return torch.stack([
        f_lin, f_log, f_inv, p_n,
        gs1_r, gs1_i, gs1_m,
        gs2_r, gs2_i, gs2_m,
        gl1_r, gl1_i, gl1_m, gl1_m2,
        gl2_r, gl2_i, gl2_m,
        gl3_r, gl3_i, gl3_m,
        c12, s12,
    ], dim=-1)


class UWBFullPAActiveSurrogate(nn.Module):
    def __init__(self, in_dim: int = 22, hidden: int = 384, n_blocks: int = 5, dropout: float = 0.04):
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
        pdc_w = F.softplus(raw[..., 1] + 2.0) * 5.0 + 0.5
        pin_w = F.softplus(raw[..., 2] + 0.2) * 0.5 + 0.002
        gin_r = 0.98 * torch.tanh(0.5 * raw[..., 3] - 0.6)
        gin_i = 0.98 * torch.tanh(0.5 * raw[..., 4])
        return torch.stack([pdel_dbm, pdc_w, pin_w, gin_r, gin_i], dim=-1)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=HERE / "uwb_0p5_4g" / "uwb_0p5_4g_hb_points.csv")
    parser.add_argument("--out", type=Path, default=HERE / "uwb_0p5_4g" / "full_pa_uwb_0p5_4g_surrogate.pt")
    parser.add_argument("--ensemble", type=int, default=3)
    parser.add_argument("--hidden", type=int, default=384)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=260)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.6e-3)
    parser.add_argument("--patience", type=int, default=45)
    parser.add_argument("--seed", type=int, default=202640)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(args.csv, encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    print(f"[UWB Active Train] 加载 {len(rows)} 点 ({args.csv.name}) | device={device}", flush=True)

    def col(k):
        return np.array([float(r[k]) for r in rows], dtype=np.float32)

    f_ghz = col("Freq_Hz") / 1e9
    pavs = col("Pavs_dBm")
    x_all = build_uwb_pa_features_torch(
        torch.from_numpy(f_ghz), torch.from_numpy(pavs),
        torch.from_numpy(col("Gs1_re")), torch.from_numpy(col("Gs1_im")),
        torch.from_numpy(col("Gs2_re")), torch.from_numpy(col("Gs2_im")),
        torch.from_numpy(col("Gl1_re")), torch.from_numpy(col("Gl1_im")),
        torch.from_numpy(col("Gl2_re")), torch.from_numpy(col("Gl2_im")),
        torch.from_numpy(col("Gl3_re")), torch.from_numpy(col("Gl3_im")),
    )
    y_all = torch.from_numpy(np.stack([col("Pdel_dBm"), col("Pdc_W"), col("Pin_W"), col("Gin_re"), col("Gin_im")], axis=-1))

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(rows))
    n_te = int(0.10 * len(rows))
    n_va = int(0.10 * len(rows))
    te_idx, va_idx, tr_idx = perm[:n_te], perm[n_te:n_te + n_va], perm[n_te + n_va:]

    x_tr, y_tr = x_all[tr_idx].to(device), y_all[tr_idx].to(device)
    x_va, y_va = x_all[va_idx].to(device), y_all[va_idx].to(device)
    x_te, y_te = x_all[te_idx].to(device), y_all[te_idx].to(device)
    pav_tr = torch.from_numpy(pavs[tr_idx]).to(device)
    pav_va = torch.from_numpy(pavs[va_idx]).to(device)
    pav_te = torch.from_numpy(pavs[te_idx]).to(device)
    f_te = f_ghz[te_idx]

    xm = x_tr.mean(dim=0, keepdim=True)
    xs = x_tr.std(dim=0, keepdim=True).clamp(min=1e-4)

    def loss_fn(pred, tgt, pav_t):
        l_pdel = F.smooth_l1_loss(pred[..., 0], tgt[..., 0], beta=0.05)
        l_pdc = F.smooth_l1_loss(pred[..., 1], tgt[..., 1], beta=0.20)
        l_pin = F.smooth_l1_loss(pred[..., 2], tgt[..., 2], beta=0.02)
        l_gin = F.smooth_l1_loss(pred[..., 3:5], tgt[..., 3:5], beta=0.015)
        mp = derive_complete_pa_metrics(pred, pav_t)
        mt = derive_complete_pa_metrics(tgt, pav_t)
        l_pae = F.smooth_l1_loss(mp["PAE_avs_pct"], mt["PAE_avs_pct"], beta=0.5) * 0.12
        return 2.0 * l_pdel + 0.5 * l_pdc + 1.5 * l_pin + 6.0 * l_gin + l_pae

    models = []
    t0 = time.time()
    n_tr = len(x_tr)
    for m_id in range(args.ensemble):
        torch.manual_seed(args.seed + m_id * 101)
        m = UWBFullPAActiveSurrogate(in_dim=x_all.shape[-1], hidden=args.hidden, n_blocks=args.blocks).to(device)
        m.x_mean.copy_(xm)
        m.x_std.copy_(xs)
        opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=3e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)
        best_va, best_sd, stale = 1e9, None, 0
        tm = time.time()
        for ep in range(1, args.epochs + 1):
            m.train()
            p_idx = torch.randperm(n_tr, device=device)
            for s in range(0, n_tr, args.batch_size):
                idx = p_idx[s:s + args.batch_size]
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(m(x_tr[idx]), y_tr[idx], pav_tr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                opt.step()
            sched.step()
            if ep % 3 == 0 or ep >= args.epochs - 5:
                m.eval()
                with torch.no_grad():
                    vp = m(x_va)
                    mv = derive_complete_pa_metrics(vp, pav_va)
                    mt = derive_complete_pa_metrics(y_va, pav_va)
                    pae_mae = float((mv["PAE_avs_pct"] - mt["PAE_avs_pct"]).abs().mean())
                    pdel_mae = float((vp[..., 0] - y_va[..., 0]).abs().mean())
                    gin_mae = float(torch.hypot(vp[..., 3] - y_va[..., 3], vp[..., 4] - y_va[..., 4]).mean())
                    vscore = pae_mae + 10.0 * pdel_mae + 40.0 * gin_mae
                if vscore < best_va - 1e-4:
                    best_va = vscore
                    best_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
                    stale = 0
                else:
                    stale += 3
                if ep % 60 == 0 or ep == args.epochs:
                    print(f"  [UWB-M{m_id} Ep {ep:03d}] PAE_MAE={pae_mae:.3f}% | Pdel_MAE={pdel_mae:.4f}dB | Gin_MAE={gin_mae:.4f} ({time.time()-tm:.1f}s)", flush=True)
                if stale >= args.patience and ep >= 80:
                    print(f"  [UWB-M{m_id}] Early stop @ ep {ep} ({time.time()-tm:.1f}s)", flush=True)
                    break
        m.load_state_dict(best_sd)
        m.eval()
        models.append(m)

    with torch.no_grad():
        pred_te = torch.stack([m(x_te) for m in models], dim=0).mean(dim=0)
        mp = derive_complete_pa_metrics(pred_te, pav_te)
        mt = derive_complete_pa_metrics(y_te, pav_te)

    def band_metrics(mask):
        return {
            "n": int(mask.sum()),
            "PAE_avs_MAE_pct": round(float((mp["PAE_avs_pct"][mask] - mt["PAE_avs_pct"][mask]).abs().mean()), 4),
            "Pdel_MAE_dB": round(float((pred_te[mask, 0] - y_te[mask, 0]).abs().mean()), 4),
            "Gin_vec_MAE": round(float(torch.hypot(pred_te[mask, 3] - y_te[mask, 3], pred_te[mask, 4] - y_te[mask, 4]).mean()), 5),
        }

    m_all = np.ones(len(f_te), dtype=bool)
    metrics = {
        "train_n": int(len(tr_idx)),
        "val_n": int(len(va_idx)),
        "test_n": int(len(te_idx)),
        "elapsed_sec": round(time.time() - t0, 1),
        "all_0p5_4p2ghz": band_metrics(m_all),
        "band_0p5_1p5ghz": band_metrics((f_te >= 0.48) & (f_te < 1.5)),
        "band_1p5_3p0ghz": band_metrics((f_te >= 1.5) & (f_te < 3.0)),
        "band_3p0_4p2ghz": band_metrics((f_te >= 3.0) & (f_te <= 4.21)),
    }
    ckpt = {
        "model_class": "UWBFullPAActiveSurrogate",
        "in_dim": int(x_all.shape[-1]),
        "hidden": int(args.hidden),
        "n_blocks": int(args.blocks),
        "freq_range_ghz": [0.48, 4.20],
        "stabilizer": "Rg=6.8||Cg=3.9pF + shunt(Csh=2.2nF+Rsh=27+Lsh=2.7nH)",
        "models_state_dict": [{k: v.cpu() for k, v in m.state_dict().items()} for m in models],
        "metrics": metrics,
    }
    torch.save(ckpt, args.out)
    args.out.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print("\n================ UWB 0.5-4.2 GHz Active Surrogate Test Metrics ================")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
