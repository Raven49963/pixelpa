# -*- coding: utf-8 -*-
r"""
随机 PA 指标生成 + 四架构 12 模型 Meta-Ensemble + 完整二端口有源代理自主寻优。

流程：
  1. 在物理训练域 (2.0-3.0 GHz, CG2H40010F, RO4350B) 内随机采样一套从未见过的 PA 指标：
     子频段 [f_lo, f_hi]、最小输出功率 Pout_min、回损目标 S11_max、最大驱动预算 Pavs_max、
     最小换能增益 Gain_T_min、二次谐波反射底线以及随机偏好权重；
  2. 100% 纯随机初始化（零预置冠军种子），在 GPU 上用 v3 EM 代理 + FullPAActiveSurrogate
     跑双岛 GA 联合优化 8×8 IMN + 8×8 OMN + 连续 Pavs；
  3. 用完整 12 模型四架构 Meta-Ensemble (v2 + v3 + v4-Rational + v4-Cayley, 4× TTA)
     + 3 模型 FullPAActiveSurrogate 对归档 Top-250 候选重排并选出 #1 最优 PA，
     输出全部预测曲线、±1σ 不确定度与预测 Touchstone (.s2p)。
"""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import secrets
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from train_surrogate import CoordResNetSurrogate
from train_surrogate_v4_rational import CoordResNetRationalSurrogate
from train_surrogate_v4_cayley import CoordResNet2PortCayley
from train_full_pa_surrogate import FullPAActiveSurrogate, build_full_pa_features_torch, derive_complete_pa_metrics
from optimize_ga import build_freq_interp_weights, crossover_and_mutate, random_valid_mask
from verify_candidates import write_touchstone_s2p
from loss_fidelity_utils import (
    canonical_vflip_key,
    energy_preserving_s_aggregate,
    predict_single_tta_energy,
    select_feasible_first,
)


def load_any_em_ckpt(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    freq_hz = np.asarray(ckpt["freq_hz"], dtype=np.float64)
    cls_name = ckpt.get("model_class", "")
    arch = int(ckpt.get("arch_version", 2))
    models = []
    for sd in ckpt["models_state_dict"]:
        if cls_name == "CoordResNet2PortCayley" or "cayley" in ckpt_path.stem.lower():
            m = CoordResNet2PortCayley(
                grid_size=int(ckpt["grid_size"]),
                num_freqs=len(freq_hz),
                head_hidden=int(ckpt["head_hidden"]),
                head_dropout=float(ckpt["head_dropout"]),
                num_poles=int(ckpt.get("num_poles", 14)),
            ).to(device)
        elif cls_name == "CoordResNetRationalSurrogate" or arch >= 4:
            m = CoordResNetRationalSurrogate(
                grid_size=int(ckpt["grid_size"]),
                num_freqs=len(freq_hz),
                head_hidden=int(ckpt["head_hidden"]),
                head_dropout=float(ckpt["head_dropout"]),
                num_poles=int(ckpt.get("num_poles", 18)),
            ).to(device)
        else:
            m = CoordResNetSurrogate(
                grid_size=int(ckpt["grid_size"]),
                num_freqs=len(freq_hz),
                head_hidden=int(ckpt["head_hidden"]),
                head_dropout=float(ckpt["head_dropout"]),
                use_spectral_attn=bool(ckpt.get("use_spectral_attn", arch >= 3)),
            ).to(device)
        m.load_state_dict(sd)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models.append(m)
    return models, freq_hz


def sample_random_pa_spec(seed: int) -> dict:
    """在模型已覆盖的 2.0-3.0 GHz CG2H40010F 物理域内随机采样一套未见 PA 设计规格。"""
    rng = np.random.default_rng(seed)
    f_lo_choices = [2.000, 2.125, 2.250, 2.375]
    f_lo = float(rng.choice(f_lo_choices))
    max_steps = int(round((3.000 - f_lo) / 0.125))
    step_choices = [s for s in (4, 5, 6) if s <= max_steps]
    n_steps = int(rng.choice(step_choices))
    f_hi = round(f_lo + n_steps * 0.125, 3)
    f_eval_ghz = [round(f_lo + i * 0.125, 3) for i in range(n_steps + 1)]

    pout_min_dbm = round(float(rng.uniform(40.2, 41.0)), 1)
    s11_max_db = round(float(rng.uniform(-9.5, -7.5)) * 2.0) / 2.0
    pavs_max_dbm = round(float(rng.uniform(29.0, 30.6)), 1)
    pavs_min_dbm = round(max(26.5, pavs_max_dbm - 3.0), 1)
    gain_t_min_db = round(float(rng.uniform(10.8, 12.2)), 1)
    harm_2f0_min = round(float(rng.uniform(0.85, 0.91)), 2)

    raw_w = rng.dirichlet([2.5, 2.0, 1.2, 1.0])
    weights = {
        "w_min_pae_avs": round(float(raw_w[0]), 3),
        "w_avg_pae_avs": round(float(raw_w[1]), 3),
        "w_gain_t": round(float(raw_w[2]), 3),
        "w_pout_flatness": round(float(raw_w[3]), 3),
    }

    return {
        "seed": int(seed),
        "device": "Wolfspeed CG2H40010F (10W GaN HEMT, Vds=28V, Vgs=-2.63733V)",
        "substrate": "Rogers RO4350B 20mil (er=3.66, 8x8 pixel grid, 13.84mm x 13.84mm)",
        "f_lo_ghz": f_lo,
        "f_hi_ghz": f_hi,
        "bandwidth_mhz": int(round((f_hi - f_lo) * 1000)),
        "f_eval_ghz": f_eval_ghz,
        "pout_min_dbm": pout_min_dbm,
        "s11_max_db": s11_max_db,
        "pavs_min_dbm": pavs_min_dbm,
        "pavs_max_dbm": pavs_max_dbm,
        "gain_t_min_db": gain_t_min_db,
        "harm_2f0_min_mag": harm_2f0_min,
        "priority_weights": weights,
    }


class RandomSpecPAEvaluator:
    def __init__(self, em_models, pa_models, sim_freqs_hz: np.ndarray, spec: dict, use_tta: bool = True):
        self.em_models = em_models
        self.pa_models = pa_models
        self.device = next(em_models[0].parameters()).device
        self.sim_freqs_hz = sim_freqs_hz
        self.spec = spec
        self.f_eval_ghz = np.asarray(spec["f_eval_ghz"], dtype=np.float64)
        self.use_tta = use_tta

        f1 = self.f_eval_ghz * 1e9
        f2 = 2.0 * f1
        f3 = np.minimum(3.0 * f1, sim_freqs_hz[-1])
        for tag, fa in (("1", f1), ("2", f2), ("3", f3)):
            lo, hi, a = build_freq_interp_weights(sim_freqs_hz, fa)
            setattr(self, f"lo_{tag}", torch.tensor(lo, dtype=torch.long, device=self.device))
            setattr(self, f"hi_{tag}", torch.tensor(hi, dtype=torch.long, device=self.device))
            setattr(self, f"a_{tag}", torch.tensor(a, dtype=torch.float32, device=self.device).view(1, -1, 1))
        self.f_eval_t = torch.tensor(self.f_eval_ghz, dtype=torch.float32, device=self.device)
        bm = (sim_freqs_hz >= 2.0 * f1.min() - 0.05e9) & (sim_freqs_hz <= 2.0 * f1.max() + 0.05e9)
        self.band_2f0_idx = torch.tensor(np.where(bm)[0], dtype=torch.long, device=self.device)

    def _interp(self, s_bf6: torch.Tensor, tag: str) -> torch.Tensor:
        lo, hi, a = getattr(self, f"lo_{tag}"), getattr(self, f"hi_{tag}"), getattr(self, f"a_{tag}")
        return (1.0 - a) * s_bf6[:, lo, :] + a * s_bf6[:, hi, :]

    @torch.no_grad()
    def predict_em(self, masks_np: np.ndarray):
        x = torch.from_numpy(masks_np.astype(np.float32)).to(self.device)
        preds = torch.stack([predict_single_tta_energy(m, x, use_tta=self.use_tta) for m in self.em_models], dim=0)
        return energy_preserving_s_aggregate(preds), preds.std(dim=0, unbiased=False)

    @torch.no_grad()
    def evaluate_pairs(self, imn_np: np.ndarray, omn_np: np.ndarray, pavs_gen_np: np.ndarray, return_full_s: bool = False):
        s_imn_m, s_imn_std = self.predict_em(imn_np)
        s_omn_m, s_omn_std = self.predict_em(omn_np)

        si1 = self._interp(s_imn_m, "1")
        si2 = self._interp(s_imn_m, "2")
        so1 = self._interp(s_omn_m, "1")
        so2 = self._interp(s_omn_m, "2")
        so3 = self._interp(s_omn_m, "3")

        gs1_r, gs1_i = si1[..., 4], si1[..., 5]
        gs2_r, gs2_i = si2[..., 4], si2[..., 5]
        gl1_r, gl1_i = so1[..., 0], so1[..., 1]
        gl2_r, gl2_i = so2[..., 0], so2[..., 1]
        gl3_r, gl3_i = so3[..., 0], so3[..., 1]

        s21i_m2 = si1[..., 2] ** 2 + si1[..., 3] ** 2
        s22i_m2 = gs1_r ** 2 + gs1_i ** 2
        g_av_imn = torch.clamp(s21i_m2 / torch.clamp(1.0 - s22i_m2, min=1e-3), min=1e-3, max=1.0)
        s21o_m2 = so1[..., 2] ** 2 + so1[..., 3] ** 2
        s11o_m2 = gl1_r ** 2 + gl1_i ** 2
        eta_omn = torch.clamp(s21o_m2 / torch.clamp(1.0 - s11o_m2, min=1e-3), min=1e-3, max=1.0)

        b, k = gs1_r.shape
        pavs_gen_t = torch.tensor(pavs_gen_np, dtype=torch.float32, device=self.device).view(b, 1).expand(b, k)
        pavs_gate_t = pavs_gen_t + 10.0 * torch.log10(g_av_imn)

        fg = self.f_eval_t.unsqueeze(0).expand(b, k)
        feats = build_full_pa_features_torch(
            fg, pavs_gate_t, gs1_r, gs1_i, gs2_r, gs2_i, gl1_r, gl1_i, gl2_r, gl2_i, gl3_r, gl3_i
        ).reshape(b * k, -1)

        s_imn_c = torch.stack([
            torch.complex(si1[..., 0], si1[..., 1]),
            torch.complex(si1[..., 2], si1[..., 3]),
            torch.complex(si1[..., 4], si1[..., 5]),
        ], dim=-1)

        pa_stack = torch.stack([m(feats) for m in self.pa_models], dim=0).reshape(len(self.pa_models), b, k, 5)
        n_m = len(self.pa_models)
        ms = derive_complete_pa_metrics(
            pa_stack,
            pavs_gen_dbm=pavs_gen_t.unsqueeze(0).expand(n_m, -1, -1),
            s_imn_c=s_imn_c.unsqueeze(0).expand(n_m, -1, -1, -1),
            eta_omn=eta_omn.unsqueeze(0).expand(n_m, -1, -1),
        )

        pae = ms["PAE_pct"].mean(dim=0)
        pae_std = ms["PAE_pct"].std(dim=0, unbiased=False)
        pae_avs = ms["PAE_avs_pct"].mean(dim=0)
        pae_avs_std = ms["PAE_avs_pct"].std(dim=0, unbiased=False)
        de = ms["DE_pct"].mean(dim=0)
        pout = ms["Pout_dBm"].mean(dim=0)
        pout_std = ms["Pout_dBm"].std(dim=0, unbiased=False)
        gt = ms["Gain_T_dB"].mean(dim=0)
        s11_db = ms["S11_PA_dB"].mean(dim=0)

        min_pae_avs = pae_avs.min(dim=1).values
        avg_pae_avs = pae_avs.mean(dim=1)
        min_pout = pout.min(dim=1).values
        pout_ripple = pout.max(dim=1).values - min_pout
        min_gt = gt.min(dim=1).values
        max_s11_db = s11_db.max(dim=1).values
        min_eta_imn = g_av_imn.min(dim=1).values
        min_eta_omn = eta_omn.min(dim=1).values

        s2_band = s_omn_m[:, self.band_2f0_idx, :]
        s2_mag = torch.sqrt(s2_band[..., 0] ** 2 + s2_band[..., 1] ** 2 + 1e-8)
        harm_2f0_min = s2_mag.min(dim=1).values

        sp = self.spec
        w = sp["priority_weights"]
        harm_pen = 12.0 * torch.relu(sp["harm_2f0_min_mag"] - harm_2f0_min) + 4.0 * torch.relu(sp["harm_2f0_min_mag"] + 0.03 - s2_mag).mean(dim=1)
        s11_pen = 3.5 * torch.relu(max_s11_db - sp["s11_max_db"]) + 1.8 * torch.relu(s11_db - sp["s11_max_db"]).mean(dim=1)
        pout_pen = 18.0 * torch.relu(sp["pout_min_dbm"] - min_pout) + 6.0 * torch.relu(sp["pout_min_dbm"] - pout).mean(dim=1)
        gt_pen = 6.0 * torch.relu(sp["gain_t_min_db"] - min_gt)
        eta_pen = 35.0 * (torch.relu(0.88 - min_eta_imn) + torch.relu(0.92 - min_eta_omn))
        edge_pen = 22.0 * (
            torch.relu(torch.sqrt(s22i_m2 + 1e-8).max(dim=1).values - 0.84)
            + torch.relu(torch.sqrt(s11o_m2 + 1e-8).max(dim=1).values - 0.85)
        )
        unc_em = self._interp(s_imn_std, "1").mean(dim=(1, 2)) + self._interp(s_omn_std, "1").mean(dim=(1, 2))
        unc_pa = pae_avs_std.mean(dim=1)

        score = (
            (0.50 + 0.50 * w["w_min_pae_avs"]) * min_pae_avs
            + (0.35 + 0.50 * w["w_avg_pae_avs"]) * avg_pae_avs
            + (0.40 + 1.20 * w["w_gain_t"]) * min_gt
            - (0.80 + 2.50 * w["w_pout_flatness"]) * pout_ripple
        )
        lcb_pae_score = score - eta_pen - edge_pen - 35.0 * unc_em - 1.5 * unc_pa
        fitness = -lcb_pae_score + s11_pen + pout_pen + gt_pen + harm_pen

        out = {
            "fitness": fitness.cpu().numpy(),
            "lcb_pae_score": lcb_pae_score.cpu().numpy(),
            "min_PAE": pae.min(dim=1).values.cpu().numpy(),
            "avg_PAE": pae.mean(dim=1).cpu().numpy(),
            "max_PAE": pae.max(dim=1).values.cpu().numpy(),
            "min_PAE_avs": min_pae_avs.cpu().numpy(),
            "avg_PAE_avs": avg_pae_avs.cpu().numpy(),
            "avg_DE": de.mean(dim=1).cpu().numpy(),
            "min_Pout": min_pout.cpu().numpy(),
            "max_Pout": pout.max(dim=1).values.cpu().numpy(),
            "pout_ripple": pout_ripple.cpu().numpy(),
            "min_Gain_T": min_gt.cpu().numpy(),
            "max_S11_dB": max_s11_db.cpu().numpy(),
            "harm_2f0_min": harm_2f0_min.cpu().numpy(),
            "min_eta_imn": min_eta_imn.cpu().numpy(),
            "min_eta_omn": min_eta_omn.cpu().numpy(),
            "unc_em": unc_em.cpu().numpy(),
            "pae_curve": pae.cpu().numpy(),
            "pae_std_curve": pae_std.cpu().numpy(),
            "pae_avs_curve": pae_avs.cpu().numpy(),
            "pae_avs_std_curve": pae_avs_std.cpu().numpy(),
            "de_curve": de.cpu().numpy(),
            "pout_curve": pout.cpu().numpy(),
            "pout_std_curve": pout_std.cpu().numpy(),
            "gt_curve": gt.cpu().numpy(),
            "s11_db_curve": s11_db.cpu().numpy(),
        }
        if return_full_s:
            out["s_imn_full"] = s_imn_m.cpu().numpy()
            out["s_imn_std_full"] = s_imn_std.cpu().numpy()
            out["s_omn_full"] = s_omn_m.cpu().numpy()
            out["s_omn_std_full"] = s_omn_std.cpu().numpy()
        return fitness.cpu().numpy(), out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=None, help="随机种子（缺省则实时真随机生成）")
    parser.add_argument("--islands", type=int, default=2)
    parser.add_argument("--pop-size", type=int, default=180)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--out-dir", type=Path, default=HERE / "random_pa_bridge_demo")
    args = parser.parse_args()

    seed = int(args.seed) if args.seed is not None else int(secrets.randbelow(900000) + 100000)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    spec = sample_random_pa_spec(seed)
    (args.out_dir / "random_spec.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("=" * 72, flush=True)
    print(f"[Random-Spec] Seed={seed} | 频段: {spec['f_lo_ghz']:.3f}~{spec['f_hi_ghz']:.3f} GHz ({spec['bandwidth_mhz']} MHz)", flush=True)
    print(
        f"  Pout >= {spec['pout_min_dbm']:.1f} dBm | |S11| <= {spec['s11_max_db']:.1f} dB | "
        f"Gain_T >= {spec['gain_t_min_db']:.1f} dB | Pavs <= {spec['pavs_max_dbm']:.1f} dBm | 2f0|S11| >= {spec['harm_2f0_min_mag']:.2f}",
        flush=True,
    )
    print(f"  随机目标权重: {spec['priority_weights']}", flush=True)
    print("=" * 72, flush=True)

    # 加载全部 4 个物理架构 EM 代理家族（12 模型 Meta-Ensemble）
    v3_models, sim_freqs_hz = load_any_em_ckpt(HERE / "surrogate_ensemble_v3.pt", device)
    v2_models, _ = load_any_em_ckpt(HERE / "surrogate_ensemble.pt", device)
    v4r_models, _ = load_any_em_ckpt(HERE / "surrogate_ensemble_v4_rational.pt", device)
    v4c_models, _ = load_any_em_ckpt(HERE / "surrogate_ensemble_v4_cayley.pt", device)
    meta_em_models = v2_models + v3_models + v4r_models + v4c_models

    # 加载完整二端口有源 CG2H40010F 代理 (3 模型)
    pa_ckpt = torch.load(HERE / "full_pa" / "full_pa_active_surrogate.pt", map_location="cpu", weights_only=True)
    pa_models = []
    for sd in pa_ckpt["models_state_dict"]:
        m = FullPAActiveSurrogate(
            in_dim=int(pa_ckpt["in_dim"]),
            hidden=int(pa_ckpt["hidden"]),
            n_blocks=int(pa_ckpt["n_blocks"]),
        ).to(device)
        m.load_state_dict(sd)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        pa_models.append(m)

    # Stage 1: 纯随机初始种群（零预置冠军种子！）GPU 双岛 GA 搜索
    t0 = time.time()
    fast_ev = RandomSpecPAEvaluator(v3_models, pa_models, sim_freqs_hz, spec, use_tta=True)
    archive = {}
    for island in range(args.islands):
        rng = np.random.default_rng(seed + 1009 * (island + 1))
        pop_imn = np.stack([random_valid_mask(8, rng) for _ in range(args.pop_size)], axis=0)
        pop_omn = np.stack([random_valid_mask(8, rng) for _ in range(args.pop_size)], axis=0)
        pop_pav = rng.uniform(spec["pavs_min_dbm"], spec["pavs_max_dbm"], size=args.pop_size)

        for gen in range(1, args.generations + 1):
            fit, det = fast_ev.evaluate_pairs(pop_imn, pop_omn, pop_pav)
            order = np.argsort(fit)
            for idx in order[:20]:
                # 修复左右翻转端口交换 Bug：仅允许上下镜像去重，严格保留 Port1/Port2 朝向！
                key = (canonical_vflip_key(pop_imn[idx]) + canonical_vflip_key(pop_omn[idx])).hex()
                if key not in archive or float(fit[idx]) < archive[key]["fast_fitness"]:
                    archive[key] = {
                        "imn": pop_imn[idx].copy(),
                        "omn": pop_omn[idx].copy(),
                        "pavs_dbm": float(pop_pav[idx]),
                        "fast_fitness": float(fit[idx]),
                    }
            if gen == 1 or gen % 50 == 0 or gen == args.generations:
                b = order[0]
                print(
                    f"  [Island {island} Gen {gen:03d}/{args.generations}] fit={fit[b]:.2f} | "
                    f"PAE_avs={det['min_PAE_avs'][b]:.1f}~{det['avg_PAE_avs'][b]:.1f}% | "
                    f"Pout>={det['min_Pout'][b]:.2f}dBm | Gt>={det['min_Gain_T'][b]:.1f}dB | "
                    f"S11<={det['max_S11_dB'][b]:.1f}dB | Pavs={pop_pav[b]:.1f}dBm",
                    flush=True,
                )

            next_imn = [pop_imn[i].copy() for i in order[:8]]
            next_omn = [pop_omn[i].copy() for i in order[:8]]
            next_pav = [float(pop_pav[i]) for i in order[:8]]
            n_inj = int(args.pop_size * (0.20 * (1.0 - 0.65 * gen / args.generations)))
            for _ in range(n_inj):
                next_imn.append(random_valid_mask(8, rng))
                next_omn.append(random_valid_mask(8, rng))
                next_pav.append(float(rng.uniform(spec["pavs_min_dbm"], spec["pavs_max_dbm"])))
            mut_rate = 0.09 - 0.055 * (gen / args.generations)
            while len(next_imn) < args.pop_size:
                t1 = rng.integers(0, args.pop_size, size=4)
                t2 = rng.integers(0, args.pop_size, size=4)
                i1, i2 = t1[np.argmin(fit[t1])], t2[np.argmin(fit[t2])]
                c_imn = crossover_and_mutate(pop_imn[i1], pop_imn[i2], rng, mut_rate)
                c_omn = crossover_and_mutate(pop_omn[i1], pop_omn[i2], rng, mut_rate)
                if c_imn is not None and c_omn is not None:
                    next_imn.append(c_imn)
                    next_omn.append(c_omn)
                    p_new = 0.5 * (pop_pav[i1] + pop_pav[i2]) + float(rng.normal(0.0, 0.30))
                    next_pav.append(float(np.clip(p_new, spec["pavs_min_dbm"], spec["pavs_max_dbm"])))
            pop_imn = np.stack(next_imn[:args.pop_size], axis=0)
            pop_omn = np.stack(next_omn[:args.pop_size], axis=0)
            pop_pav = np.array(next_pav[:args.pop_size], dtype=np.float64)

    ga_elapsed = time.time() - t0

    # Stage 2: 用 12 模型四架构 Meta-Ensemble 重排 Top-200，抑制单模型外推偏差！
    t1 = time.time()
    cands = sorted(archive.values(), key=lambda x: x["fast_fitness"])[:200]
    imn_batch = np.stack([c["imn"] for c in cands], axis=0)
    omn_batch = np.stack([c["omn"] for c in cands], axis=0)
    pav_batch = np.array([round(c["pavs_dbm"], 1) for c in cands], dtype=np.float64)

    meta_ev = RandomSpecPAEvaluator(meta_em_models, pa_models, sim_freqs_hz, spec, use_tta=True)
    # 分块避免显存峰值，严格按可行解优先选优！
    lcb_all, pout_all, s11_all, gt_all, h2_all = [], [], [], [], []
    for start in range(0, len(cands), 50):
        _, d_sub = meta_ev.evaluate_pairs(imn_batch[start:start + 50], omn_batch[start:start + 50], pav_batch[start:start + 50])
        lcb_all.append(d_sub["lcb_pae_score"])
        pout_all.append(d_sub["pout_curve"])
        s11_all.append(d_sub["s11_db_curve"])
        gt_all.append(d_sub["gt_curve"])
        h2_all.append(d_sub["harm_2f0_min"])
    best_i, feas_diag = select_feasible_first(
        np.concatenate(lcb_all, axis=0),
        np.concatenate(pout_all, axis=0),
        np.concatenate(s11_all, axis=0),
        np.concatenate(gt_all, axis=0),
        np.concatenate(h2_all, axis=0),
        spec,
    )

    best_imn = imn_batch[best_i : best_i + 1]
    best_omn = omn_batch[best_i : best_i + 1]
    best_pav = np.array([float(pav_batch[best_i])], dtype=np.float64)
    _, best_det = meta_ev.evaluate_pairs(best_imn, best_omn, best_pav, return_full_s=True)
    rerank_elapsed = time.time() - t1

    np.save(args.out_dir / "best_imn_mask.npy", best_imn[0].astype(np.uint8), allow_pickle=False)
    np.save(args.out_dir / "best_omn_mask.npy", best_omn[0].astype(np.uint8), allow_pickle=False)

    write_touchstone_s2p(
        args.out_dir / "pred_IMN.s2p",
        sim_freqs_hz,
        best_det["s_imn_full"][0],
        comment=f"Meta-Ensemble 12-model predicted IMN (seed={seed})",
    )
    write_touchstone_s2p(
        args.out_dir / "pred_OMN.s2p",
        sim_freqs_hz,
        best_det["s_omn_full"][0],
        comment=f"Meta-Ensemble 12-model predicted OMN (seed={seed})",
    )

    np.savez(
        args.out_dir / "surrogate_predictions.npz",
        freq_hz=sim_freqs_hz,
        f_eval_ghz=np.asarray(spec["f_eval_ghz"], dtype=np.float64),
        s_imn=best_det["s_imn_full"][0],
        s_imn_std=best_det["s_imn_std_full"][0],
        s_omn=best_det["s_omn_full"][0],
        s_omn_std=best_det["s_omn_std_full"][0],
        pae_pa=best_det["pae_curve"][0],
        pae_pa_std=best_det["pae_std_curve"][0],
        pae_avs=best_det["pae_avs_curve"][0],
        pae_avs_std=best_det["pae_avs_std_curve"][0],
        de=best_det["de_curve"][0],
        pout=best_det["pout_curve"][0],
        pout_std=best_det["pout_std_curve"][0],
        gain_t=best_det["gt_curve"][0],
        s11_ls_db=best_det["s11_db_curve"][0],
    )

    selection = {
        "seed": seed,
        "feasibility_selection": feas_diag,
        "ga_time_sec": round(ga_elapsed, 2),
        "meta_rerank_time_sec": round(rerank_elapsed, 2),
        "total_design_time_sec": round(ga_elapsed + rerank_elapsed, 2),
        "em_model_count": len(meta_em_models),
        "pa_model_count": len(pa_models),
        "pavs_dbm": float(best_pav[0]),
        "imn_fill_pct": round(float(best_imn[0].mean() * 100.0), 1),
        "omn_fill_pct": round(float(best_omn[0].mean() * 100.0), 1),
        "imn_sha256": hashlib.sha256(best_imn[0].tobytes()).hexdigest()[:16],
        "omn_sha256": hashlib.sha256(best_omn[0].tobytes()).hexdigest()[:16],
        "surrogate_summary": {
            "min_PAE_avs_pct": round(float(best_det["min_PAE_avs"][0]), 2),
            "avg_PAE_avs_pct": round(float(best_det["avg_PAE_avs"][0]), 2),
            "min_PAE_PA_pct": round(float(best_det["min_PAE"][0]), 2),
            "avg_PAE_PA_pct": round(float(best_det["avg_PAE"][0]), 2),
            "max_PAE_PA_pct": round(float(best_det["max_PAE"][0]), 2),
            "avg_DE_pct": round(float(best_det["avg_DE"][0]), 2),
            "min_Pout_dBm": round(float(best_det["min_Pout"][0]), 2),
            "max_Pout_dBm": round(float(best_det["max_Pout"][0]), 2),
            "pout_ripple_dB": round(float(best_det["pout_ripple"][0]), 2),
            "min_Gain_T_dB": round(float(best_det["min_Gain_T"][0]), 2),
            "max_S11_LS_dB": round(float(best_det["max_S11_dB"][0]), 2),
            "harm_2f0_min_mag": round(float(best_det["harm_2f0_min"][0]), 3),
            "em_epistemic_std": round(float(best_det["unc_em"][0]), 4),
        },
    }
    (args.out_dir / "surrogate_selection.json").write_text(
        json.dumps(selection, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"\n[Surrogate Winner] Total={selection['total_design_time_sec']:.1f}s | Pavs={selection['pavs_dbm']:.1f} dBm\n"
        f"  预测 PAE_avs: min {selection['surrogate_summary']['min_PAE_avs_pct']:.2f}% / avg {selection['surrogate_summary']['avg_PAE_avs_pct']:.2f}%\n"
        f"  预测 PAE_PA : {selection['surrogate_summary']['min_PAE_PA_pct']:.2f}% ~ {selection['surrogate_summary']['max_PAE_PA_pct']:.2f}% (avg {selection['surrogate_summary']['avg_PAE_PA_pct']:.2f}%)\n"
        f"  预测 Pout   : {selection['surrogate_summary']['min_Pout_dBm']:.2f} ~ {selection['surrogate_summary']['max_Pout_dBm']:.2f} dBm (纹波 {selection['surrogate_summary']['pout_ripple_dB']:.2f} dB)\n"
        f"  预测 Gain_T >= {selection['surrogate_summary']['min_Gain_T_dB']:.2f} dB | |S11_LS| <= {selection['surrogate_summary']['max_S11_LS_dB']:.2f} dB | 2f0|S11| >= {selection['surrogate_summary']['harm_2f0_min_mag']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
