# -*- coding: utf-8 -*-
r"""
方向 5 进阶（v4-Cayley）：2 端口精确无源互易 Cayley 导纳域 (Y = L L^T + j B -> S = (I-Y)(I+Y)^{-1})
+ 共享复极点-留数 Foster 电纳分支 + 边连通感知 + 频域自注意力代理模型！

为什么从 S 参数直接输出升级为 2×2 Cayley 导纳域？
  在高频 4-12 GHz，S 参数出现极尖锐的谐振谷和 180° 相位跳变；而在导纳域 Y = G + jB 中，
  这些尖锐谐振对应于平滑的电纳 B(w) 过零点/极点！通过精确 2×2 闭式 Cayley 变换：
      S = (I - Y)(I + Y)^{-1}，其中 G = L L^T ≻ 0，B = B^T
  不仅数学 100% 保证互易且严格无源 (sigma_max(S) < 1.0000)，还能自然解析刻画高频尖锐谐振！
"""

from argparse import ArgumentParser
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_surrogate import (
    ResSEBlock,
    SpectralResBlock1D,
    SpectralAttention1D,
    augment_d2_4x,
    canonical_d2_key,
    compute_metrics,
    load_dataset,
    predict_ensemble,
    predict_single_tta,
    save_eval_plot,
    stratified_d2_split,
)
from train_surrogate_v4_rational import extract_copper_edge_features


class ExactCayley2PortLayer(nn.Module):
    """2×2 复对称正实导纳 Y = L L^T + jB -> 精确闭式 Cayley 变换 S = (I-Y)(I+Y)^{-1}（无 SVD 抵消，纯实数极速实现）。"""

    def forward(self, raw6: torch.Tensor) -> torch.Tensor:
        # raw6: (B, F, 6) -> [l00, l10, l11, b11, b21, b22]
        l00 = F.softplus(raw6[..., 0] - 1.5) * 0.55 + 1e-4
        l10 = raw6[..., 1] * 0.55
        l11 = F.softplus(raw6[..., 2] - 1.5) * 0.55 + 1e-4

        # G = L L^T (对称正定)
        g11 = l00 * l00
        g21 = l00 * l10
        g22 = l10 * l10 + l11 * l11

        # 广动态范围电纳 B = B^T，支持高 Q 谐振逼近短路 (|B|>>1) 与开路 (|B|≈0)
        b11 = raw6[..., 3] * (1.4 + 0.30 * raw6[..., 3] ** 2)
        b21 = raw6[..., 4] * (1.4 + 0.30 * raw6[..., 4] ** 2)
        b22 = raw6[..., 5] * (1.4 + 0.30 * raw6[..., 5] ** 2)

        # 2×2 复对称矩阵 M = I + Y, N = I - Y -> S = M^{-1} N 的解析闭式解（比 generic solve 快 10x 且精确！）
        m11 = torch.complex(1.0 + g11, b11)
        m21 = torch.complex(g21, b21)
        m22 = torch.complex(1.0 + g22, b22)

        n11 = torch.complex(1.0 - g11, -b11)
        n21 = torch.complex(-g21, -b21)
        n22 = torch.complex(1.0 - g22, -b22)

        det = m11 * m22 - m21 * m21
        # 由 Re(M) = I + G >= I 数学保证 |det| >= 1.0，永不除零！
        inv_det = 1.0 / det
        s11 = (m22 * n11 - m21 * n21) * inv_det
        s21 = (-m21 * n11 + m11 * n21) * inv_det
        s22 = (-m21 * n21 + m11 * n22) * inv_det

        return torch.stack([s11.real, s11.imag, s21.real, s21.imag, s22.real, s22.imag], dim=-1)


class FosterPoleSusceptanceHead(nn.Module):
    """在导纳域叠加共享复极点-留数分支，直接刻画高频高 Q 谐振电纳跳变。"""

    def __init__(self, latent_dim: int, num_freqs: int = 80, num_poles: int = 14):
        super().__init__()
        self.num_poles = num_poles
        self.num_freqs = num_freqs
        self.register_buffer("w_grid", torch.linspace(0.0, 1.0, num_freqs))
        self.register_buffer("w_init", torch.linspace(0.10, 1.02, num_poles))
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, 2 * num_poles + 3 * num_poles),
        )
        nn.init.zeros_(self.mlp[-1].bias)
        nn.init.normal_(self.mlp[-1].weight, std=0.02)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        b = z.shape[0]
        m = self.num_poles
        raw = self.mlp(z)
        alpha = F.softplus(raw[:, :m] - 1.2) * 0.14 + 0.015
        omega = self.w_init.unsqueeze(0) + 0.10 * torch.tanh(raw[:, m:2 * m])
        res = raw[:, 2 * m:].view(b, 3, m)

        w = self.w_grid.view(1, self.num_freqs, 1)
        dm = w - omega.unsqueeze(1)
        a = alpha.unsqueeze(1)
        # Lorentzian 奇对称电纳基函数 -(w - omega) / (alpha^2 + (w - omega)^2)
        kern = -dm / (a * a + dm * dm + 1e-6) * 0.06  # (B, F, M)
        b_pole = torch.einsum("bfm,bcm->bfc", kern, res)  # (B, F, 3) -> [b11, b21, b22]
        return b_pole


class CoordResNet2PortCayley(nn.Module):
    def __init__(self, grid_size: int = 8, num_freqs: int = 80, head_hidden: int = 256, head_dropout: float = 0.10, num_poles: int = 14):
        super().__init__()
        self.grid_size = grid_size
        self.num_freqs = num_freqs
        self.head_hidden = head_hidden
        self.head_dropout = head_dropout
        self.num_poles = num_poles

        coords = torch.linspace(-1.0, 1.0, grid_size)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        port_mask = torch.zeros(grid_size, grid_size)
        for r in (grid_size // 2 - 1, grid_size // 2):
            port_mask[r, 0] = 1.0
            port_mask[r, -1] = -1.0
        self.register_buffer("static_ch", torch.stack([xx, yy, port_mask], dim=0).unsqueeze(0))

        t = torch.linspace(0.0, 1.0, num_freqs)
        pe_list = [t, t * 2.0 - 1.0]
        for k in range(1, 18):
            ang = 2.0 * math.pi * k * t
            pe_list.append(torch.sin(ang))
            pe_list.append(torch.cos(ang))
        freq_pe = torch.stack(pe_list, dim=0).unsqueeze(0)
        self.register_buffer("freq_pe", freq_pe)

        self.stem = nn.Sequential(nn.Conv2d(7, 56, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(56), nn.SiLU())
        self.blocks = nn.Sequential(
            ResSEBlock(56, 72, dilation=1, dropout=0.04),
            ResSEBlock(72, 104, dilation=2, dropout=0.05),
            ResSEBlock(104, 128, dilation=1, dropout=0.05),
            ResSEBlock(128, 128, dilation=2, dropout=0.05),
            ResSEBlock(128, 128, dilation=1, dropout=0.04),
        )
        self.reduce = nn.Sequential(nn.Conv2d(128, 24, kernel_size=1, bias=False), nn.BatchNorm2d(24), nn.SiLU())
        self.spatial_proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(24 * grid_size * grid_size, head_hidden), nn.LayerNorm(head_hidden), nn.SiLU(), nn.Dropout(head_dropout),
            nn.Linear(head_hidden, head_hidden), nn.LayerNorm(head_hidden), nn.SiLU(),
        )

        spec_ch = 144
        self.spec_in = nn.Sequential(nn.Conv1d(head_hidden + freq_pe.shape[1], spec_ch, kernel_size=1, bias=False), nn.GroupNorm(8, spec_ch), nn.SiLU())
        self.spec_blocks = nn.ModuleList([
            SpectralResBlock1D(spec_ch, head_hidden, dilation=1, dropout=head_dropout * 0.6),
            SpectralResBlock1D(spec_ch, head_hidden, dilation=2, dropout=head_dropout * 0.6),
            SpectralResBlock1D(spec_ch, head_hidden, dilation=4, dropout=head_dropout * 0.5),
            SpectralResBlock1D(spec_ch, head_hidden, dilation=1, dropout=0.0),
        ])
        self.spec_attn = SpectralAttention1D(spec_ch, num_heads=4, dropout=head_dropout * 0.5)
        self.spec_out = nn.Conv1d(spec_ch, 6, kernel_size=1)
        self.foster_head = FosterPoleSusceptanceHead(head_hidden, num_freqs=num_freqs, num_poles=num_poles)
        self.cayley = ExactCayley2PortLayer()

    def forward(self, mask: torch.Tensor) -> torch.Tensor:
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        b = mask.shape[0]
        x = torch.cat([mask, extract_copper_edge_features(mask), self.static_ch.expand(b, -1, -1, -1)], dim=1)
        z = self.spatial_proj(self.reduce(self.blocks(self.stem(x))))
        z_seq = z.unsqueeze(-1).expand(-1, -1, self.num_freqs)
        h = self.spec_in(torch.cat([z_seq, self.freq_pe.expand(b, -1, -1)], dim=1))
        for i, blk in enumerate(self.spec_blocks):
            h = blk(h, z)
            if i == 2:
                h = self.spec_attn(h)
        raw6 = self.spec_out(h).transpose(1, 2)
        b_pole = self.foster_head(z)
        raw6 = torch.cat([raw6[..., :3], raw6[..., 3:] + b_pole], dim=-1)
        return self.cayley(raw6)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "colab_bundle" / "colab_dataset.npz")
    parser.add_argument("--al-data", type=Path, nargs="*", default=[])
    parser.add_argument("--al-weight", type=float, default=2.0)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "surrogate_ensemble_v4_cayley.pt")
    parser.add_argument("--ensemble", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=220)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--patience", type=int, default=55)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device} | v4-Cayley (2x2 Exact Cayley Y-Domain + Foster Pole-Residue)", flush=True)

    pixels, s6, freq_hz = load_dataset(args.data)
    tr_idx, va_idx, te_idx = stratified_d2_split(pixels, seed=args.seed, val_ratio=0.1, test_ratio=0.1)
    heldout = {canonical_d2_key(m) for m in pixels[va_idx]} | {canonical_d2_key(m) for m in pixels[te_idx]}

    p_tr, s_tr = pixels[tr_idx], s6[tr_idx]
    w_tr = np.ones(len(p_tr), dtype=np.float32)
    for al_p in args.al_data:
        ap, as6, af = load_dataset(al_p)
        keep = np.array([canonical_d2_key(m) not in heldout for m in ap], dtype=bool)
        ap, as6 = ap[keep], as6[keep]
        p_tr = np.concatenate([p_tr, ap], axis=0)
        s_tr = np.concatenate([s_tr, as6], axis=0)
        w_tr = np.concatenate([w_tr, np.full(len(ap), args.al_weight, dtype=np.float32)], axis=0)

    p_tr_aug, s_tr_aug, w_tr_aug = augment_d2_4x(p_tr, s_tr, w_tr)
    x_tr_dev = torch.from_numpy(p_tr_aug.astype(np.float32)).to(device)
    y_tr_dev = torch.from_numpy(s_tr_aug.astype(np.float32)).to(device)
    w_tr_dev = torch.from_numpy(w_tr_aug.astype(np.float32)).to(device)
    x_va_dev = torch.from_numpy(pixels[va_idx].astype(np.float32)).to(device)
    y_va_np = s6[va_idx].astype(np.float32)
    x_te = torch.from_numpy(pixels[te_idx].astype(np.float32))
    y_te = torch.from_numpy(s6[te_idx].astype(np.float32))

    fw = np.ones(len(freq_hz), dtype=np.float32)
    fw[(freq_hz >= 1.8e9) & (freq_hz <= 4.2e9)] = 2.5
    fw[(freq_hz > 4.2e9) & (freq_hz <= 6.5e9)] = 2.1
    fw[freq_hz > 6.5e9] = 1.6
    fw = fw / fw.mean()
    fw_t = torch.tensor(fw, device=device).view(1, -1, 1)

    def loss_fn(pred, target, sw):
        sw3 = sw.view(-1, 1, 1)
        l_ri = (F.smooth_l1_loss(pred, target, beta=0.035, reduction="none") * fw_t * sw3).mean()
        def m3(s):
            return torch.stack([
                torch.sqrt(s[..., 0]**2 + s[..., 1]**2 + 1e-8),
                torch.sqrt(s[..., 2]**2 + s[..., 3]**2 + 1e-8),
                torch.sqrt(s[..., 4]**2 + s[..., 5]**2 + 1e-8),
            ], dim=-1)
        l_mag = (torch.abs(torch.log(m3(pred) + 0.04) - torch.log(m3(target) + 0.04)) * fw_t * sw3).mean()
        l_sm = (F.l1_loss(pred[:, 1:] - pred[:, :-1], target[:, 1:] - target[:, :-1], reduction="none") * sw3).mean()
        return l_ri + 0.14 * l_mag + 0.06 * l_sm

    models = []
    for m_id in range(args.ensemble):
        seed_m = args.seed + m_id * 101
        torch.manual_seed(seed_m)
        model = CoordResNet2PortCayley(grid_size=8, num_freqs=len(freq_hz)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)
        gen = torch.Generator(device=device).manual_seed(seed_m)
        best_sc, best_sd, bad = float("inf"), None, 0
        t0 = time.time()
        n_tr = len(x_tr_dev)
        for ep in range(1, args.epochs + 1):
            model.train()
            perm = torch.randperm(n_tr, generator=gen, device=device)
            for st in range(0, n_tr, args.batch_size):
                idx = perm[st:st + args.batch_size]
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(x_tr_dev[idx]), y_tr_dev[idx], w_tr_dev[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                vp = predict_single_tta(model, x_va_dev, use_tta=True).cpu().numpy()
            vm = compute_metrics(vp, y_va_np, freq_hz)
            sc = 0.45 * vm["vec_mae_fund_2_4ghz"] + 0.25 * vm["vec_mae_4_6ghz"] + 0.30 * vm["vec_mae_harm_4_12ghz"]
            if sc < best_sc - 1e-5:
                best_sc = sc
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
            if ep == 1 or ep % 50 == 0 or ep == args.epochs:
                print(f"  [Cayley2P-M{m_id} Ep {ep:03d}] 2-3G={vm['vec_mae_2_3ghz']:.4f} | 4-6G={vm['vec_mae_4_6ghz']:.4f} | 4-12G={vm['vec_mae_harm_4_12ghz']:.4f} | all={vm['vec_mae_all']:.4f} ({time.time()-t0:.1f}s)", flush=True)
            if bad >= args.patience:
                print(f"  [Cayley2P-M{m_id}] Early stop at ep {ep} (best={best_sc:.4f}, {time.time()-t0:.1f}s)", flush=True)
                break
        model.load_state_dict(best_sd)
        model.eval()
        models.append(model)

    pred_te_t, std_te_t = predict_ensemble(models, x_te, use_tta=True)
    pred_te, std_te = pred_te_t.numpy(), std_te_t.numpy()
    metrics = compute_metrics(pred_te, y_te.numpy(), freq_hz)
    te_e = np.mean(np.abs(pred_te - y_te.numpy()), axis=(1, 2))
    te_s = np.mean(std_te, axis=(1, 2))
    metrics["uncertainty_error_corr"] = float(np.corrcoef(te_e, te_s)[0, 1]) if np.std(te_s) > 1e-8 else 0.0

    print("\n================ 测试集集成验收报告 (v4-Cayley 2-Port Y-Domain + Foster + 4x TTA) ================")
    for k, v in metrics.items():
        print(f"  {k:24s}: {v:.5f}")
    print("=================================================================================================", flush=True)

    torch.save({
        "arch_version": 5,
        "model_class": "CoordResNet2PortCayley",
        "grid_size": 8, "num_freqs": int(len(freq_hz)), "head_hidden": 256, "head_dropout": 0.10, "num_poles": 14,
        "freq_hz": freq_hz.tolist(), "channels": ["ReS11", "ImS11", "ReS21", "ImS21", "ReS22", "ImS22"],
        "models_state_dict": [{k: v.cpu() for k, v in m.state_dict().items()} for m in models],
        "test_metrics": metrics,
    }, args.out)
    args.out.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    save_eval_plot(pixels[te_idx], pred_te, std_te, y_te.numpy(), freq_hz, args.out.with_name(f"{args.out.stem}_eval.png"))


if __name__ == "__main__":
    main()
