# -*- coding: utf-8 -*-
"""
Train UWB-calibrated v5-TopoRing EM surrogate (0.50 - 4.20 GHz broadband weighting + loss fidelity)
on all 675 Momentum samples, evaluated strictly on the same 60-sample blind test split (seed=2026).
"""

from argparse import ArgumentParser
import copy
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
SURR_DIR = HERE.parent
PIXELS_ROOT = SURR_DIR.parent
sys.path.insert(0, str(SURR_DIR))

from train_surrogate import (
    augment_d2_4x,
    canonical_d2_key,
    compute_metrics,
    load_dataset,
    save_eval_plot,
    stratified_d2_split,
)
from train_surrogate_v5_toporing import (
    CoordResNetV5TopoRing,
    TopoPhysicsFeatureExtractor,
)
from loss_fidelity_utils import (
    compute_gav_eta_energy_torch,
    predict_ensemble_energy,
    predict_single_tta_energy,
)


class UWBLossFidelitySParamLoss(nn.Module):
    """Broadband 0.5-4.25 GHz S-parameter + insertion-loss fidelity loss."""

    def __init__(self, freq_hz: np.ndarray):
        super().__init__()
        fw = np.ones(len(freq_hz), dtype=np.float32)
        fw[(freq_hz >= 0.5e9) & (freq_hz < 2.0e9)] = 2.0
        fw[(freq_hz >= 2.0e9) & (freq_hz < 3.0e9)] = 3.2
        fw[(freq_hz >= 3.0e9) & (freq_hz <= 4.25e9)] = 4.2
        fw[(freq_hz > 4.25e9) & (freq_hz <= 8.2e9)] = 2.4
        fw[freq_hz > 8.2e9] = 1.3
        fw = fw / fw.mean()
        self.register_buffer("freq_w", torch.tensor(fw).view(1, -1, 1))

        fund_idx = np.where((freq_hz >= 0.5e9) & (freq_hz <= 4.25e9))[0]
        self.register_buffer("fund_idx", torch.tensor(fund_idx, dtype=torch.long))
        self.fund_scale = float(len(fund_idx)) / float(len(freq_hz))

    def forward(self, pred: torch.Tensor, sig_raw: torch.Tensor, target: torch.Tensor, sample_w: torch.Tensor) -> torch.Tensor:
        sw = sample_w.view(-1, 1, 1)
        l_ri = (F.smooth_l1_loss(pred, target, beta=0.035, reduction="none") * self.freq_w * sw).mean()

        def mag3(s):
            return torch.stack([
                torch.sqrt(s[..., 0] ** 2 + s[..., 1] ** 2 + 1e-8),
                torch.sqrt(s[..., 2] ** 2 + s[..., 3] ** 2 + 1e-8),
                torch.sqrt(s[..., 4] ** 2 + s[..., 5] ** 2 + 1e-8),
            ], dim=-1)

        l_mag = (torch.abs(torch.log(mag3(pred) + 0.04) - torch.log(mag3(target) + 0.04)) * self.freq_w * sw).mean()
        l_raw = (F.relu(sig_raw - 1.02) ** 2 * sw.squeeze(-1)).mean()
        l_sm = (F.l1_loss(pred[:, 1:, :] - pred[:, :-1, :], target[:, 1:, :] - target[:, :-1, :], reduction="none") * sw).mean()

        p_f = pred[:, self.fund_idx, :]
        t_f = target[:, self.fund_idx, :]
        sw_f = sample_w.view(-1, 1)
        gav_p, eta_p, e1_p, e2_p = compute_gav_eta_energy_torch(p_f, denom_min=0.10)
        gav_t, eta_t, e1_t, e2_t = compute_gav_eta_energy_torch(t_f, denom_min=0.10)
        m_gav = ((1.0 - (t_f[..., 4] ** 2 + t_f[..., 5] ** 2)) > 0.12).float()
        m_eta = ((1.0 - (t_f[..., 0] ** 2 + t_f[..., 1] ** 2)) > 0.12).float()
        l_gav = (F.smooth_l1_loss(gav_p, gav_t, beta=0.025, reduction="none") * m_gav * sw_f).mean()
        l_eta = (F.smooth_l1_loss(eta_p, eta_t, beta=0.025, reduction="none") * m_eta * sw_f).mean()
        l_eng = 0.5 * ((F.smooth_l1_loss(e1_p, e1_t, beta=0.025, reduction="none") + F.smooth_l1_loss(e2_p, e2_t, beta=0.025, reduction="none")) * sw_f).mean()
        l_loss_fid = self.fund_scale * (l_gav + l_eta + l_eng)

        return l_ri + 0.14 * l_mag + 0.08 * l_raw + 0.08 * l_sm + 0.06 * l_loss_fid


def band_vec_mae(pred_np: np.ndarray, true_np: np.ndarray, freq_hz: np.ndarray, f_lo: float, f_hi: float) -> float:
    m = (freq_hz >= f_lo - 1e6) & (freq_hz <= f_hi + 1e6)
    errs = [
        np.abs((pred_np[:, m, k] + 1j * pred_np[:, m, k + 1]) - (true_np[:, m, k] + 1j * true_np[:, m, k + 1]))
        for k in (0, 2, 4)
    ]
    return float(np.mean(errs))


def uwb_loss_metrics(pred_np: np.ndarray, true_np: np.ndarray, freq_hz: np.ndarray) -> dict:
    m = (freq_hz >= 0.5e9 - 1e6) & (freq_hz <= 4.0e9 + 1e6)
    pf = torch.from_numpy(pred_np[:, m, :].astype(np.float32))
    tf = torch.from_numpy(true_np[:, m, :].astype(np.float32))
    gav_p, eta_p, _, _ = compute_gav_eta_energy_torch(pf, denom_min=0.05)
    gav_t, eta_t, _, _ = compute_gav_eta_energy_torch(tf, denom_min=0.05)
    gav_bias = float(10.0 * np.log10(max(float(gav_p.mean()), 1e-6) / max(float(gav_t.mean()), 1e-6)))
    eta_bias = float(10.0 * np.log10(max(float(eta_p.mean()), 1e-6) / max(float(eta_t.mean()), 1e-6)))
    return {
        "gav_bias_dB_0p5_4g": round(gav_bias, 4),
        "gav_mae_0p5_4g": round(float((gav_p - gav_t).abs().mean()), 5),
        "eta_bias_dB_0p5_4g": round(eta_bias, 4),
        "eta_mae_0p5_4g": round(float((eta_p - eta_t).abs().mean()), 5),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "surrogate_v5_uwb_0p5_4g.pt")
    parser.add_argument("--ensemble", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--patience", type=int, default=65)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pixels, s6, freq_hz = load_dataset(SURR_DIR / "colab_bundle" / "colab_dataset.npz")
    tr_idx, va_idx, te_idx = stratified_d2_split(pixels, seed=args.seed, val_ratio=0.1, test_ratio=0.1)
    heldout = {canonical_d2_key(m) for m in pixels[va_idx]} | {canonical_d2_key(m) for m in pixels[te_idx]}

    p_tr, s_tr = pixels[tr_idx], s6[tr_idx]
    w_tr = np.ones(len(p_tr), dtype=np.float32)
    seen = {canonical_d2_key(m) for m in p_tr}

    al_sources = [
        (PIXELS_ROOT / "al_round1" / "colab_bundle" / "al_round1_dataset.npz", 1.5),
        (PIXELS_ROOT / "al_round2_dual" / "colab_bundle" / "al_round2_dual_dataset.npz", 1.6),
        (PIXELS_ROOT / "al_round3_ring" / "al_round3_ring_dataset.npz", 1.8),
    ]
    for al_path, w_val in al_sources:
        if not al_path.exists():
            continue
        ap, as6, af = load_dataset(al_path)
        assert np.allclose(af, freq_hz, rtol=0, atol=1000.0)
        keep = []
        for j, m in enumerate(ap):
            k = canonical_d2_key(m)
            if k in heldout or k in seen:
                continue
            seen.add(k)
            keep.append(j)
        if keep:
            p_tr = np.concatenate([p_tr, ap[keep]], axis=0)
            s_tr = np.concatenate([s_tr, as6[keep]], axis=0)
            w_tr = np.concatenate([w_tr, np.full(len(keep), w_val, dtype=np.float32)], axis=0)

    p_tr_aug, s_tr_aug, w_tr_aug = augment_d2_4x(p_tr, s_tr, w_tr)
    print(f"[UWB-EM] device={device} | raw_train={len(p_tr)} -> aug={len(p_tr_aug)} | val={len(va_idx)} | test={len(te_idx)}", flush=True)

    x_tr_dev = torch.from_numpy(p_tr_aug.astype(np.float32)).to(device)
    y_tr_dev = torch.from_numpy(s_tr_aug.astype(np.float32)).to(device)
    w_tr_dev = torch.from_numpy(w_tr_aug.astype(np.float32)).to(device)
    x_va_dev = torch.from_numpy(pixels[va_idx].astype(np.float32)).to(device)
    y_va_np = s6[va_idx].astype(np.float32)
    x_te = torch.from_numpy(pixels[te_idx].astype(np.float32))
    y_te_np = s6[te_idx].astype(np.float32)

    criterion = UWBLossFidelitySParamLoss(freq_hz).to(device)
    topo_pre = TopoPhysicsFeatureExtractor(grid_size=8).to(device)
    with torch.no_grad():
        tr_topo_4ch, tr_topo_sc = topo_pre(x_tr_dev.unsqueeze(1))

    models = []
    t0 = time.time()
    n_tr = len(x_tr_dev)
    for m_id in range(args.ensemble):
        seed_m = args.seed + m_id * 173
        torch.manual_seed(seed_m)
        np.random.seed(seed_m)
        model = CoordResNetV5TopoRing(grid_size=8, num_freqs=len(freq_hz), head_hidden=256, head_dropout=0.10, num_poles=20).to(device)
        ema_model = copy.deepcopy(model)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1.2e-3)
        best_val, best_sd, stale = 1e9, None, 0
        tm = time.time()

        for ep in range(1, args.epochs + 1):
            lr_cur = args.lr * (ep / 8.0) if ep <= 8 else args.lr * (0.02 + 0.49 * (1.0 + math.cos(math.pi * (ep - 8) / max(1, args.epochs - 8))))
            for pg in opt.param_groups:
                pg["lr"] = lr_cur

            model.train()
            perm = torch.randperm(n_tr, device=device)
            for s in range(0, n_tr, args.batch_size):
                idx = perm[s : s + args.batch_size]
                opt.zero_grad(set_to_none=True)
                pred, sig_raw = model(x_tr_dev[idx], return_raw=True, precomputed_topo=(tr_topo_4ch[idx], tr_topo_sc[idx]))
                loss = criterion(pred, sig_raw, y_tr_dev[idx], w_tr_dev[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

            with torch.no_grad():
                if ep <= 15:
                    for pe, pm in zip(ema_model.parameters(), model.parameters()):
                        pe.copy_(pm)
                else:
                    for pe, pm in zip(ema_model.parameters(), model.parameters()):
                        pe.mul_(0.88).add_(pm, alpha=0.12)
                for be, bm in zip(ema_model.buffers(), model.buffers()):
                    be.copy_(bm)

            if ep % 4 == 0 or ep >= args.epochs - 8:
                eval_m = ema_model if ep >= 32 else model
                eval_m.eval()
                with torch.no_grad():
                    va_pred = predict_single_tta_energy(eval_m, x_va_dev, use_tta=True).cpu().numpy()
                e_05_30 = band_vec_mae(va_pred, y_va_np, freq_hz, 0.5e9, 3.0e9)
                e_30_42 = band_vec_mae(va_pred, y_va_np, freq_hz, 3.0e9, 4.2e9)
                e_42_82 = band_vec_mae(va_pred, y_va_np, freq_hz, 4.2e9, 8.2e9)
                lf = uwb_loss_metrics(va_pred, y_va_np, freq_hz)
                va_score = 0.30 * e_05_30 + 0.42 * e_30_42 + 0.18 * e_42_82 + 0.45 * (lf["gav_mae_0p5_4g"] + lf["eta_mae_0p5_4g"])
                if va_score < best_val - 1e-5:
                    best_val = va_score
                    best_sd = {k: v.detach().cpu().clone() for k, v in eval_m.state_dict().items()}
                    stale = 0
                else:
                    stale += 4
                if ep % 60 == 0 or ep == args.epochs:
                    print(f"  [M{m_id} ep {ep:03d}] 0.5-3G={e_05_30:.4f} 3-4.2G={e_30_42:.4f} 4.2-8.2G={e_42_82:.4f} score={va_score:.4f} ({time.time()-tm:.1f}s)", flush=True)
                if stale >= args.patience and ep >= 90:
                    print(f"  [M{m_id}] Early stop @ ep {ep} ({time.time()-tm:.1f}s)", flush=True)
                    break

        model.load_state_dict(best_sd)
        model.eval()
        models.append(model)

    mean_t, std_t, _ = predict_ensemble_energy(models, x_te, use_tta=True, batch_size=64)
    mean_p, std_p = mean_t.numpy(), std_t.numpy()
    metrics = compute_metrics(mean_p, y_te_np, freq_hz)
    metrics["uwb_subbands"] = {
        "vec_mae_0p5_1p0g": round(band_vec_mae(mean_p, y_te_np, freq_hz, 0.5e9, 1.0e9), 5),
        "vec_mae_1p0_1p5g": round(band_vec_mae(mean_p, y_te_np, freq_hz, 1.0e9, 1.5e9), 5),
        "vec_mae_1p5_2p0g": round(band_vec_mae(mean_p, y_te_np, freq_hz, 1.5e9, 2.0e9), 5),
        "vec_mae_2p0_3p0g": round(band_vec_mae(mean_p, y_te_np, freq_hz, 2.0e9, 3.0e9), 5),
        "vec_mae_3p0_4p0g": round(band_vec_mae(mean_p, y_te_np, freq_hz, 3.0e9, 4.0e9), 5),
        "vec_mae_0p5_4p0g": round(band_vec_mae(mean_p, y_te_np, freq_hz, 0.5e9, 4.0e9), 5),
        "vec_mae_4p0_6p0g": round(band_vec_mae(mean_p, y_te_np, freq_hz, 4.0e9, 6.0e9), 5),
        "vec_mae_6p0_8p0g": round(band_vec_mae(mean_p, y_te_np, freq_hz, 6.0e9, 8.0e9), 5),
    }
    metrics["uwb_loss_fidelity"] = uwb_loss_metrics(mean_p, y_te_np, freq_hz)
    metrics["elapsed_sec"] = round(time.time() - t0, 1)

    ckpt = {
        "arch_version": 5,
        "model_class": "CoordResNetV5TopoRing",
        "loss_fidelity": True,
        "uwb_calibrated": True,
        "grid_size": 8,
        "num_freqs": len(freq_hz),
        "freq_hz": freq_hz.tolist(),
        "head_hidden": 256,
        "head_dropout": 0.10,
        "num_poles": 20,
        "models_state_dict": [m.state_dict() for m in models],
        "metrics": metrics,
        "train_raw_count": int(len(p_tr)),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, args.out)
    args.out.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    save_eval_plot(pixels[te_idx], mean_p, std_p, y_te_np, freq_hz, args.out.with_name(f"{args.out.stem}_eval.png"))
    print("\n=== UWB v5-TopoRing Blind Test Metrics ===")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
