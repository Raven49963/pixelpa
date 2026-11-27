# -*- coding: utf-8 -*-
r"""
升级版端到端 PA 代理寻优 + ADS-Bridge 2.3.5 闭环验证（专治全部 3 大误差根因！）：
  1. EM 代理升级：引入全新 AL Round 3 (683 组含环腔高 Q 样本) 训练的 `v5-TopoRing`
     (精确 GPU BFS 封闭环腔 + 端口测地电长度 + 20 极点有理头) 与重训 `v3-R3`，
     组成 5 物理架构 15 模型 Meta-Ensemble (`v5-TopoRing + v3-R3 + v4-Rational + v4-Cayley + v2`)；
  2. 偏置级联升级：内嵌 `RealBiasCascadeLayer`，直接把真实贴片栅/漏极偏置网络与 100 pF 隔直电容
     的解析 S 参数精确级联到 IMN/OMN，从物理方程层面消除 `L2 -> L3` 偏置寄生失谐！
  3. 抗 OOD 风险感知选优 (LCB End-to-End Risk Guard)：
     不再只平均 S 参数！将 5 个独立物理 EM 家族的预测分别穿过 `RealBiasCascadeLayer + FullPAActiveSurrogate`，
     直接计算端到端 `std(PAE_avs)`, `std(Pout)`, `std(|S11|)` 的非线性放大不确定度，
     以 LCB (Lower Confidence Bound) 严防优化器钻入高 Q 环腔盲区！
"""

from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import stat
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PIXELS_ROOT = HERE.parent
ADS_BRIDGE_DIR = Path(os.environ.get("RF_ADS_BRIDGE_DIR", "ads-bridge")).resolve()
ADS_PYTHON = Path(os.environ.get("RF_ADS_PYTHON", "ads-python")).resolve()
PDK_DIR = Path(os.environ.get("RF_ADS_PDK_DIR", "CG2H40010F")).resolve()

sys.path.insert(0, str(ADS_BRIDGE_DIR))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PIXELS_ROOT))

import bridge
import rf_compress
from em_checkpoints import load_em_family
from train_surrogate import draw_pixel_layout
from train_full_pa_surrogate import FullPAActiveSurrogate, build_full_pa_features_torch, derive_complete_pa_metrics
from optimize_ga import build_freq_interp_weights, crossover_and_mutate, random_valid_mask
from verify_candidates import write_touchstone_s2p
from loss_fidelity_utils import (
    canonical_vflip_key,
    energy_preserving_s_aggregate,
    predict_single_tta_energy,
    select_feasible_first,
    write_dc_anchored_s2p_from_file,
)
from real_bias_cascade import (
    apply_real_bias_to_imn_s6,
    apply_real_bias_to_omn_s6,
    real_drain_bias_block_s,
    real_gate_bias_block_s,
)
from random_pa_surrogate_design import sample_random_pa_spec
from random_pa_ads_bridge_verify import (
    _ideal_bias_body,
    _real_bias_body,
    build_hb_freq_netlist,
    build_power_sweep_netlist,
    build_sp_netlist,
    complex_vec_mae,
    mask_to_bridge_layout_shapes,
    parse_bridge_datasets_via_ads_python,
    run_momentum_em_via_ads_python,
)


class RiskAwareRealBiasEvaluator:
    """
    内嵌真实贴片偏置级联 (RealBiasCascadeLayer) + 跨物理架构端到端不确定度传播 (LCB Risk Guard) 评估器。
    """

    def __init__(
        self,
        em_families: list[tuple[str, list]],
        pa_models,
        sim_freqs_hz: np.ndarray,
        spec: dict,
        use_tta: bool = True,
        center_family_names: tuple[str, ...] | None = ("v5_losscalib", "v3_losscalib"),
    ):
        self.em_families = em_families
        self.pa_models = pa_models
        self.device = next(em_families[0][1][0].parameters()).device
        self.sim_freqs_hz = sim_freqs_hz
        self.spec = spec
        self.f_eval_ghz = np.asarray(spec["f_eval_ghz"], dtype=np.float64)
        self.use_tta = use_tta
        # 双通道解耦：若加载了 LossCalib 家族，中心预测与导出 .s2p 严格由 LossCalib 家族保能量聚合生成（零假损耗），
        # 而全部 5 物理架构家族共同参与 OOD 跨架构不确定度估计与 LCB 风险守卫！
        if center_family_names is not None and any(fn in center_family_names for fn, _ in em_families):
            self.center_family_names = set(center_family_names)
        else:
            self.center_family_names = {fn for fn, _ in em_families}

        f_t = torch.tensor(sim_freqs_hz, dtype=torch.float32, device=self.device)
        self.s_gblock = real_gate_bias_block_s(f_t)
        self.s_dblock = real_drain_bias_block_s(f_t)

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
    def _eval_one_em_pair(self, s_imn_raw: torch.Tensor, s_omn_raw: torch.Tensor, pavs_gen_t: torch.Tensor):
        # 物理级联真实栅极/漏极偏置与 100 pF 隔直电容！
        s_imn = apply_real_bias_to_imn_s6(s_imn_raw, self.s_gblock)
        s_omn = apply_real_bias_to_omn_s6(s_omn_raw, self.s_dblock)

        si1, si2 = self._interp(s_imn, "1"), self._interp(s_imn, "2")
        so1, so2, so3 = self._interp(s_omn, "1"), self._interp(s_omn, "2"), self._interp(s_omn, "3")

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

        n_m = len(self.pa_models)
        pa_stack = torch.stack([m(feats) for m in self.pa_models], dim=0).reshape(n_m, b, k, 5)
        ms = derive_complete_pa_metrics(
            pa_stack,
            pavs_gen_dbm=pavs_gen_t.unsqueeze(0).expand(n_m, -1, -1),
            s_imn_c=s_imn_c.unsqueeze(0).expand(n_m, -1, -1, -1),
            eta_omn=eta_omn.unsqueeze(0).expand(n_m, -1, -1),
        )
        return {
            "PAE_pct": ms["PAE_pct"].mean(dim=0),
            "PAE_avs_pct": ms["PAE_avs_pct"].mean(dim=0),
            "DE_pct": ms["DE_pct"].mean(dim=0),
            "Pout_dBm": ms["Pout_dBm"].mean(dim=0),
            "Gain_T_dB": ms["Gain_T_dB"].mean(dim=0),
            "S11_PA_dB": ms["S11_PA_dB"].mean(dim=0),
            "g_av_imn": g_av_imn,
            "eta_omn": eta_omn,
            "s22i_mag": torch.sqrt(s22i_m2 + 1e-8),
            "s11o_mag": torch.sqrt(s11o_m2 + 1e-8),
        }

    @torch.no_grad()
    def evaluate_pairs(
        self,
        imn_np: np.ndarray,
        omn_np: np.ndarray,
        pavs_gen_np: np.ndarray,
        member_wise_risk: bool = True,
        return_full_s: bool = False,
    ):
        x_imn = torch.from_numpy(imn_np.astype(np.float32)).to(self.device)
        x_omn = torch.from_numpy(omn_np.astype(np.float32)).to(self.device)
        b = len(imn_np)
        k = len(self.f_eval_ghz)
        pavs_gen_t = torch.tensor(pavs_gen_np, dtype=torch.float32, device=self.device).view(b, 1).expand(b, k)

        # 按物理架构家族分别以保能量无源方式预测 S 参数（消除复数平均 Jensen 假损耗！）
        fam_imn, fam_omn = [], []
        all_imn, all_omn = [], []
        ctr_imn, ctr_omn = [], []
        for fname, models in self.em_families:
            pi = torch.stack([predict_single_tta_energy(m, x_imn, use_tta=self.use_tta) for m in models], dim=0)
            po = torch.stack([predict_single_tta_energy(m, x_omn, use_tta=self.use_tta) for m in models], dim=0)
            fam_imn.append(energy_preserving_s_aggregate(pi))
            fam_omn.append(energy_preserving_s_aggregate(po))
            all_imn.append(pi)
            all_omn.append(po)
            if fname in self.center_family_names:
                ctr_imn.append(pi)
                ctr_omn.append(po)

        all_imn_cat = torch.cat(all_imn, dim=0)
        all_omn_cat = torch.cat(all_omn, dim=0)
        ctr_imn_cat = torch.cat(ctr_imn, dim=0)
        ctr_omn_cat = torch.cat(ctr_omn, dim=0)
        # 中心 S 参数严格来自 LossCalib 家族保能量聚合；OOD 不确定度来自全部 5 物理架构 15 模型！
        s_imn_mean = energy_preserving_s_aggregate(ctr_imn_cat)
        s_omn_mean = energy_preserving_s_aggregate(ctr_omn_cat)
        s_imn_std = all_imn_cat.std(dim=0, unbiased=False)
        s_omn_std = all_omn_cat.std(dim=0, unbiased=False)

        # 统一中心预测曲线与导出 .s2p 路径：中心曲线严格由最终导出的保能量聚合 S 参数直接计算！
        base_o = self._eval_one_em_pair(s_imn_mean, s_omn_mean, pavs_gen_t)
        pae = base_o["PAE_pct"]
        pae_avs = base_o["PAE_avs_pct"]
        de = base_o["DE_pct"]
        pout = base_o["Pout_dBm"]
        gt = base_o["Gain_T_dB"]
        s11_db = base_o["S11_PA_dB"]
        g_av_imn, eta_omn = base_o["g_av_imn"], base_o["eta_omn"]
        s22i_mag, s11o_mag = base_o["s22i_mag"], base_o["s11o_mag"]

        if member_wise_risk and len(fam_imn) >= 2:
            # 成员家族分布严格仅用于端到端不确定度带宽与 LCB 风险惩罚，不再篡改中心曲线！
            fam_out = [self._eval_one_em_pair(si, so, pavs_gen_t) for si, so in zip(fam_imn, fam_omn)]
            pae_std = torch.stack([o["PAE_pct"] for o in fam_out], dim=0).std(dim=0, unbiased=False)
            pae_avs_std = torch.stack([o["PAE_avs_pct"] for o in fam_out], dim=0).std(dim=0, unbiased=False)
            pout_std = torch.stack([o["Pout_dBm"] for o in fam_out], dim=0).std(dim=0, unbiased=False)
            s11_std = torch.stack([o["S11_PA_dB"] for o in fam_out], dim=0).std(dim=0, unbiased=False)
        else:
            pae_std = torch.zeros_like(pae)
            pae_avs_std = torch.zeros_like(pae_avs)
            pout_std = torch.zeros_like(pout)
            s11_std = torch.zeros_like(s11_db)

        min_pae_avs = pae_avs.min(dim=1).values
        avg_pae_avs = pae_avs.mean(dim=1)
        min_pout = pout.min(dim=1).values
        pout_ripple = pout.max(dim=1).values - min_pout
        min_gt = gt.min(dim=1).values
        max_s11_db = s11_db.max(dim=1).values
        min_eta_imn = g_av_imn.min(dim=1).values
        min_eta_omn = eta_omn.min(dim=1).values

        s2_band = s_omn_mean[:, self.band_2f0_idx, :]
        s2_mag = torch.sqrt(s2_band[..., 0] ** 2 + s2_band[..., 1] ** 2 + 1e-8)
        harm_2f0_min = s2_mag.min(dim=1).values

        sp = self.spec
        w = sp["priority_weights"]
        harm_pen = 12.0 * torch.relu(sp["harm_2f0_min_mag"] - harm_2f0_min) + 4.0 * torch.relu(sp["harm_2f0_min_mag"] + 0.03 - s2_mag).mean(dim=1)
        s11_pen = 3.5 * torch.relu(max_s11_db - sp["s11_max_db"]) + 1.8 * torch.relu(s11_db - sp["s11_max_db"]).mean(dim=1)
        pout_pen = 18.0 * torch.relu(sp["pout_min_dbm"] - min_pout) + 6.0 * torch.relu(sp["pout_min_dbm"] - pout).mean(dim=1)
        gt_pen = 6.0 * torch.relu(sp["gain_t_min_db"] - min_gt)
        eta_pen = 35.0 * (torch.relu(0.84 - min_eta_imn) + torch.relu(0.90 - min_eta_omn))
        edge_pen = 22.0 * (torch.relu(s22i_mag.max(dim=1).values - 0.84) + torch.relu(s11o_mag.max(dim=1).values - 0.85))

        # 重点强化：IMN 认识论不确定度 2.5× 权重 + 端到端 LCB 风险惩罚 (std_PAE, std_Pout, std_S11)
        unc_imn_f = self._interp(s_imn_std, "1").mean(dim=(1, 2))
        unc_omn_f = self._interp(s_omn_std, "1").mean(dim=(1, 2))
        unc_em_weighted = 2.5 * unc_imn_f + 1.0 * unc_omn_f
        e2e_risk_pen = (
            2.4 * pae_avs_std.mean(dim=1)
            + 1.2 * pae_avs_std.max(dim=1).values
            + 10.0 * pout_std.mean(dim=1)
            + 1.6 * s11_std.mean(dim=1)
            + 55.0 * unc_em_weighted
        )

        score = (
            (0.50 + 0.50 * w["w_min_pae_avs"]) * min_pae_avs
            + (0.35 + 0.50 * w["w_avg_pae_avs"]) * avg_pae_avs
            + (0.40 + 1.20 * w["w_gain_t"]) * min_gt
            - (0.80 + 2.50 * w["w_pout_flatness"]) * pout_ripple
        )
        lcb_pae_score = score - e2e_risk_pen - eta_pen - edge_pen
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
            "unc_imn_f": unc_imn_f.cpu().numpy(),
            "unc_omn_f": unc_omn_f.cpu().numpy(),
            "pae_avs_e2e_std": pae_avs_std.mean(dim=1).cpu().numpy(),
            "s11_e2e_std": s11_std.mean(dim=1).cpu().numpy(),
            "pae_curve": pae.cpu().numpy(),
            "pae_avs_curve": pae_avs.cpu().numpy(),
            "pae_avs_std_curve": pae_avs_std.cpu().numpy(),
            "de_curve": de.cpu().numpy(),
            "pout_curve": pout.cpu().numpy(),
            "pout_std_curve": pout_std.cpu().numpy(),
            "gt_curve": gt.cpu().numpy(),
            "s11_db_curve": s11_db.cpu().numpy(),
            "s11_std_curve": s11_std.cpu().numpy(),
        }
        if return_full_s:
            out["s_imn_full"] = s_imn_mean.cpu().numpy()
            out["s_omn_full"] = s_omn_mean.cpu().numpy()
        return fitness.cpu().numpy(), out


def run_one_end_to_end_benchmark(spec: dict, out_dir: Path, em_families: list, pa_models, sim_freqs_hz: np.ndarray, ga_gens: int = 100):
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(spec["seed"])
    f_lo, f_hi = float(spec["f_lo_ghz"]), float(spec["f_hi_ghz"])
    f_eval_ghz = np.asarray(spec["f_eval_ghz"], dtype=np.float64)
    (out_dir / "random_spec.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=" * 74, flush=True)
    print(f"[v5-Optimized PA] Seed={seed} | 频段 {f_lo:.3f}~{f_hi:.3f} GHz | Pout>={spec['pout_min_dbm']} dBm | |S11|<={spec['s11_max_db']} dB", flush=True)
    print("=" * 74, flush=True)

    # Stage 1: 纯随机初始化双岛 GA（用 v5-LossCalib/TopoRing + v3-LossCalib/R3 双主力家族实时含风险搜索）
    t0 = time.time()
    fast_fams = [f for f in em_families if f[0] in ("v5_losscalib", "v3_losscalib", "v5_toporing", "v3_r3")] or em_families[:2]
    fast_ev = RiskAwareRealBiasEvaluator(fast_fams, pa_models, sim_freqs_hz, spec, use_tta=True)
    pop_size = 160
    archive = {}
    for island in range(2):
        rng = np.random.default_rng(seed + 2029 * (island + 1))
        pop_imn = np.stack([random_valid_mask(8, rng) for _ in range(pop_size)], axis=0)
        pop_omn = np.stack([random_valid_mask(8, rng) for _ in range(pop_size)], axis=0)
        pop_pav = rng.uniform(spec["pavs_min_dbm"], spec["pavs_max_dbm"], size=pop_size)

        for gen in range(1, ga_gens + 1):
            fit, det = fast_ev.evaluate_pairs(pop_imn, pop_omn, pop_pav, member_wise_risk=True)
            order = np.argsort(fit)
            for idx in order[:20]:
                # 修复左右翻转端口交换 Bug：PA GA 归档仅允许上下镜像去重，严格保留 Port1(50Ω) 与 Port2(Gate/Drain) 朝向！
                key = (canonical_vflip_key(pop_imn[idx]) + canonical_vflip_key(pop_omn[idx])).hex()
                if key not in archive or float(fit[idx]) < archive[key]["fast_fitness"]:
                    archive[key] = {
                        "imn": pop_imn[idx].copy(),
                        "omn": pop_omn[idx].copy(),
                        "pavs_dbm": float(pop_pav[idx]),
                        "fast_fitness": float(fit[idx]),
                    }
            if gen == 1 or gen % 50 == 0 or gen == ga_gens:
                b = order[0]
                print(
                    f"  [Island {island} Gen {gen:03d}/{ga_gens}] fit={fit[b]:.2f} | "
                    f"PAE_avs={det['min_PAE_avs'][b]:.1f}~{det['avg_PAE_avs'][b]:.1f}% (e2e_std={det['pae_avs_e2e_std'][b]:.2f}%) | "
                    f"Pout>={det['min_Pout'][b]:.2f} | S11<={det['max_S11_dB'][b]:.1f}dB | Pavs={pop_pav[b]:.1f}",
                    flush=True,
                )
            next_imn = [pop_imn[i].copy() for i in order[:8]]
            next_omn = [pop_omn[i].copy() for i in order[:8]]
            next_pav = [float(pop_pav[i]) for i in order[:8]]
            n_inj = int(pop_size * (0.20 * (1.0 - 0.65 * gen / ga_gens)))
            for _ in range(n_inj):
                next_imn.append(random_valid_mask(8, rng))
                next_omn.append(random_valid_mask(8, rng))
                next_pav.append(float(rng.uniform(spec["pavs_min_dbm"], spec["pavs_max_dbm"])))
            mut_rate = 0.09 - 0.055 * (gen / ga_gens)
            while len(next_imn) < pop_size:
                t1 = rng.integers(0, pop_size, size=4)
                t2 = rng.integers(0, pop_size, size=4)
                i1, i2 = t1[np.argmin(fit[t1])], t2[np.argmin(fit[t2])]
                c_imn = crossover_and_mutate(pop_imn[i1], pop_imn[i2], rng, mut_rate)
                c_omn = crossover_and_mutate(pop_omn[i1], pop_omn[i2], rng, mut_rate)
                if c_imn is not None and c_omn is not None:
                    next_imn.append(c_imn)
                    next_omn.append(c_omn)
                    p_new = 0.5 * (pop_pav[i1] + pop_pav[i2]) + float(rng.normal(0.0, 0.30))
                    next_pav.append(float(np.clip(p_new, spec["pavs_min_dbm"], spec["pavs_max_dbm"])))
            pop_imn = np.stack(next_imn[:pop_size], axis=0)
            pop_omn = np.stack(next_omn[:pop_size], axis=0)
            pop_pav = np.array(next_pav[:pop_size], dtype=np.float64)

    # Stage 2: 5 架构 15 模型 OOD 信任域守卫 + LossCalib 中心预测严格可行解优先选优！
    cands = sorted(archive.values(), key=lambda x: x["fast_fitness"])[:200]
    imn_b = np.stack([c["imn"] for c in cands], axis=0)
    omn_b = np.stack([c["omn"] for c in cands], axis=0)
    pav_b = np.array([round(c["pavs_dbm"], 1) for c in cands], dtype=np.float64)
    full_ev = RiskAwareRealBiasEvaluator(em_families, pa_models, sim_freqs_hz, spec, use_tta=True)
    lcb_all, pout_all, s11_all, gt_all, h2_all, unc_all, pstd_all = [], [], [], [], [], [], []
    for s in range(0, len(cands), 40):
        _, d_sub = full_ev.evaluate_pairs(imn_b[s : s + 40], omn_b[s : s + 40], pav_b[s : s + 40], member_wise_risk=True)
        lcb_all.append(d_sub["lcb_pae_score"])
        pout_all.append(d_sub["pout_curve"])
        s11_all.append(d_sub["s11_db_curve"])
        gt_all.append(d_sub["gt_curve"])
        h2_all.append(d_sub["harm_2f0_min"])
        unc_all.append(d_sub["unc_imn_f"] + d_sub["unc_omn_f"])
        pstd_all.append(d_sub["pae_avs_e2e_std"])
    best_i, feas_diag = select_feasible_first(
        np.concatenate(lcb_all, axis=0),
        np.concatenate(pout_all, axis=0),
        np.concatenate(s11_all, axis=0),
        np.concatenate(gt_all, axis=0),
        np.concatenate(h2_all, axis=0),
        spec,
        em_unc_arr=np.concatenate(unc_all, axis=0),
        e2e_pae_std_arr=np.concatenate(pstd_all, axis=0),
    )
    print(f"[Feasibility-First] {json.dumps(feas_diag, ensure_ascii=False)}", flush=True)
    best_imn = imn_b[best_i : best_i + 1]
    best_omn = omn_b[best_i : best_i + 1]
    best_pav = np.array([float(pav_b[best_i])], dtype=np.float64)
    _, best_det = full_ev.evaluate_pairs(best_imn, best_omn, best_pav, member_wise_risk=True, return_full_s=True)
    design_elapsed = time.time() - t0

    np.save(out_dir / "best_imn_mask.npy", best_imn[0].astype(np.uint8), allow_pickle=False)
    np.save(out_dir / "best_omn_mask.npy", best_omn[0].astype(np.uint8), allow_pickle=False)
    pred_imn_s2p = out_dir / "pred_IMN.s2p"
    pred_omn_s2p = out_dir / "pred_OMN.s2p"
    write_touchstone_s2p(pred_imn_s2p, sim_freqs_hz, best_det["s_imn_full"][0], comment=f"v5 Meta-Ensemble predicted IMN (seed={seed})")
    write_touchstone_s2p(pred_omn_s2p, sim_freqs_hz, best_det["s_omn_full"][0], comment=f"v5 Meta-Ensemble predicted OMN (seed={seed})")

    pavs_dbm = float(best_pav[0])
    print(
        f"[v5 Winner ({design_elapsed:.1f}s)] Pavs={pavs_dbm:.1f} dBm | "
        f"Pred(RealBias) PAE_avs={best_det['min_PAE_avs'][0]:.2f}~{best_det['avg_PAE_avs'][0]:.2f}% (std={best_det['pae_avs_e2e_std'][0]:.2f}%) | "
        f"Pout={best_det['min_Pout'][0]:.2f}~{best_det['max_Pout'][0]:.2f} dBm | S11<={best_det['max_S11_dB'][0]:.2f} dB",
        flush=True,
    )

    # Stage 3: ADS-Bridge 2.3.5 建工作区 + 版图 + GDSII + 真实 Momentum EM + 真实 L3 PCB 仿真
    def _force_rm(func, path_str, _exc):
        os.chmod(path_str, stat.S_IWRITE)
        func(path_str)

    ws_path = out_dir / f"pa_v5_seed{seed}_wrk"
    if ws_path.exists():
        shutil.rmtree(ws_path, onexc=_force_rm)
    wf = bridge.headless_workflow(
        ws_path,
        [
            {"op": "library.create", "args": {"name": "RandomPA_V5_lib", "layout_technology": True}},
            {"op": "layout.build", "args": {"design": "RandomPA_V5_lib:IMN_pixel:layout", "shapes": mask_to_bridge_layout_shapes(best_imn[0])}},
            {"op": "layout.export_gds", "args": {"design": "RandomPA_V5_lib:IMN_pixel:layout"}},
            {"op": "layout.build", "args": {"design": "RandomPA_V5_lib:OMN_pixel:layout", "shapes": mask_to_bridge_layout_shapes(best_omn[0])}},
            {"op": "layout.export_gds", "args": {"design": "RandomPA_V5_lib:OMN_pixel:layout"}},
        ],
        write=True,
        create_workspace=True,
        timeout=120.0,
    )
    shutil.copy2(Path(wf["steps"][2]["artifact"]), out_dir / "IMN_pixel.gds")
    shutil.copy2(Path(wf["steps"][4]["artifact"]), out_dir / "OMN_pixel.gds")

    run_momentum_em_via_ads_python(out_dir, out_dir / "best_imn_mask.npy", out_dir / "best_omn_mask.npy")
    real_imn_s2p = out_dir / "real_IMN.s2p"
    real_omn_s2p = out_dir / "real_OMN.s2p"
    # 为 1 MHz - 12 GHz 宽带稳定性生成因果直流导通低频锚定 Touchstone，替代带外常数外推！
    real_imn_dc_s2p = out_dir / "real_IMN_dc.s2p"
    real_omn_dc_s2p = out_dir / "real_OMN_dc.s2p"
    write_dc_anchored_s2p_from_file(real_imn_s2p, real_imn_dc_s2p, comment=f"DC-anchored Real IMN (seed={seed})")
    write_dc_anchored_s2p_from_file(real_omn_s2p, real_omn_dc_s2p, comment=f"DC-anchored Real OMN (seed={seed})")

    net_dir = out_dir / "bridge_netlists"
    net_dir.mkdir(exist_ok=True)
    ws_data_dir = ws_path / "data"
    ws_data_dir.mkdir(exist_ok=True)
    f_mid = 0.5 * (f_lo + f_hi)

    netlists = {
        "lvl1_surrem_ideal": build_hb_freq_netlist(_real_bias_body(pred_imn_s2p, pred_omn_s2p, True), f_lo, f_hi, pavs_dbm, "L1: SurrEM + RealBias HB (Active-only gap)"),
        "lvl2_realem_ideal": build_hb_freq_netlist(_ideal_bias_body(real_imn_s2p, real_omn_s2p), f_lo, f_hi, pavs_dbm, "L2: RealEM + IdealBias HB"),
        "lvl3_realem_real": build_hb_freq_netlist(_real_bias_body(real_imn_s2p, real_omn_s2p, True), f_lo, f_hi, pavs_dbm, "L3: RealEM + RealBias PCB HB"),
        "lvl3_sp": build_sp_netlist(real_imn_dc_s2p, real_omn_dc_s2p),
        "lvl3_powsweep": build_power_sweep_netlist(real_imn_s2p, real_omn_s2p, f_mid),
    }
    ds_map = {}
    job_ids = {}
    for key, text in netlists.items():
        ckt = net_dir / f"{key}.ckt"
        ckt.write_text(text, encoding="utf-8")
        job = bridge.simulate_netlist(
            ckt,
            model_dirs=[PDK_DIR],
            data_dir=ws_data_dir,
            save_to_data_dir=True,
            dataset_name=f"{key}.ds",
            wait=True,
            timeout=180.0,
        )
        if job.get("state") != "succeeded":
            raise RuntimeError(f"ADS-Bridge {key} 失败: {job}")
        ds_map[key] = job["dataset"]
        job_ids[key] = job["job_id"]
        print(f"  [ADS-Bridge SIM] {key}: SUCCEEDED ({job['job_id'][:10]}...)", flush=True)

    bridge.dds_build(
        ws_path,
        dataset_name="lvl3_sp",
        output_dds=ws_path / "pa_v5_signoff.dds",
        pages=[
            {
                "name": "PA_V5_Signoff",
                "plots": [
                    {"kind": "rect", "title": "dB(S(1,1))", "traces": ["dB(S(1,1))"]},
                    {"kind": "rect", "title": "dB(S(2,1))", "traces": ["dB(S(2,1))"]},
                    {"kind": "smith", "title": "S(1,1) Smith", "traces": ["S(1,1)"]},
                    {"kind": "smith", "title": "S(2,2) Smith", "traces": ["S(2,2)"]},
                ],
                "cols": 2,
            }
        ],
    )

    parsed = parse_bridge_datasets_via_ads_python(out_dir, ds_map, pavs_dbm, f_lo, f_hi)
    real_s = np.load(out_dir / "real_momentum_s.npz")
    freq_em_ghz = real_s["freq_hz"] / 1e9
    m_fund = (freq_em_ghz >= f_lo - 0.02) & (freq_em_ghz <= f_hi + 0.02)
    m_2f0 = (freq_em_ghz >= 2.0 * f_lo - 0.05) & (freq_em_ghz <= 2.0 * f_hi + 0.05)

    p_pae_avs = best_det["pae_avs_curve"][0]
    p_pae_pa = best_det["pae_curve"][0]
    p_de = best_det["de_curve"][0]
    p_pout = best_det["pout_curve"][0]
    p_gt = best_det["gt_curve"][0]
    p_s11 = best_det["s11_db_curve"][0]

    l1 = parsed["lvl1_surrem_ideal"]  # SurrEM + RealBias
    l3 = parsed["lvl3_realem_real"]   # RealEM + RealBias (TRUE PCB!)
    sp_sum = parsed["lvl3_sp"]
    pw_sum = parsed["lvl3_powsweep"]

    l1_pae_avs = np.asarray(l1["PAE_avs_pct"])
    l1_pout = np.asarray(l1["Pout_dBm"])
    l1_s11 = np.asarray(l1["S11_LS_dB"])

    l3_pae_avs = np.asarray(l3["PAE_avs_pct"])
    l3_pae_pa = np.asarray(l3["PAE_pct"])
    l3_de = np.asarray(l3["DE_pct"])
    l3_pout = np.asarray(l3["Pout_dBm"])
    l3_gt = np.asarray(l3["Gain_T_dB"])
    l3_s11 = np.asarray(l3["S11_LS_dB"])
    l3_hd2 = np.asarray(l3["HD2_dBc"])

    def mae(a, b):
        return round(float(np.mean(np.abs(a - b))), 3)

    report = {
        "seed": seed,
        "spec": spec,
        "feasibility_selection": feas_diag,
        "design_time_sec": round(design_elapsed, 2),
        "pavs_dbm": pavs_dbm,
        "workspace_path": str(ws_path),
        "dds_path": str(ws_path / "pa_v5_signoff.dds"),
        "gds": {"IMN": str(out_dir / "IMN_pixel.gds"), "OMN": str(out_dir / "OMN_pixel.gds")},
        "job_ids": job_ids,
        "em_gap": {
            "imn_fund_vec_mae": round(complex_vec_mae(best_det["s_imn_full"][0, m_fund], real_s["s_imn"][m_fund]), 4),
            "omn_fund_vec_mae": round(complex_vec_mae(best_det["s_omn_full"][0, m_fund], real_s["s_omn"][m_fund]), 4),
            "imn_2f0_vec_mae": round(complex_vec_mae(best_det["s_imn_full"][0, m_2f0], real_s["s_imn"][m_2f0]), 4),
            "omn_2f0_vec_mae": round(complex_vec_mae(best_det["s_omn_full"][0, m_2f0], real_s["s_omn"][m_2f0]), 4),
            "imn_all_vec_mae": round(complex_vec_mae(best_det["s_imn_full"][0], real_s["s_imn"]), 4),
            "omn_all_vec_mae": round(complex_vec_mae(best_det["s_omn_full"][0], real_s["s_omn"]), 4),
        },
        "gap_vs_real_pcb_L3": {
            "active_plus_realbias_cascade_MAE (L1 vs Model)": {
                "PAE_avs_pct": mae(p_pae_avs, l1_pae_avs),
                "Pout_dB": mae(p_pout, l1_pout),
                "S11_LS_dB": mae(p_s11, l1_s11),
            },
            "end_to_end_real_pcb_MAE (L3 vs Model)": {
                "PAE_avs_pct": mae(p_pae_avs, l3_pae_avs),
                "PAE_PA_pct": mae(p_pae_pa, l3_pae_pa),
                "DE_pct": mae(p_de, l3_de),
                "Pout_dB": mae(p_pout, l3_pout),
                "Gain_T_dB": mae(p_gt, l3_gt),
                "S11_LS_dB": mae(p_s11, l3_s11),
            },
        },
        "pred_summary": {
            "PAE_avs_range": [round(float(p_pae_avs.min()), 2), round(float(p_pae_avs.max()), 2)],
            "PAE_avs_avg": round(float(p_pae_avs.mean()), 2),
            "Pout_range": [round(float(p_pout.min()), 2), round(float(p_pout.max()), 2)],
            "Gain_T_range": [round(float(p_gt.min()), 2), round(float(p_gt.max()), 2)],
            "max_S11_LS_dB": round(float(p_s11.max()), 2),
        },
        "ads_real_pcb_L3_summary": {
            "PAE_avs_range": [round(float(l3_pae_avs.min()), 2), round(float(l3_pae_avs.max()), 2)],
            "PAE_avs_avg": round(float(l3_pae_avs.mean()), 2),
            "PAE_PA_range": [round(float(l3_pae_pa.min()), 2), round(float(l3_pae_pa.max()), 2)],
            "PAE_PA_avg": round(float(l3_pae_pa.mean()), 2),
            "Pout_range": [round(float(l3_pout.min()), 2), round(float(l3_pout.max()), 2)],
            "Gain_T_range": [round(float(l3_gt.min()), 2), round(float(l3_gt.max()), 2)],
            "max_S11_LS_dB": round(float(l3_s11.max()), 2),
            "max_HD2_dBc": round(float(l3_hd2.max()), 2),
            "min_K_1MHz_12GHz": round(sp_sum["min_K"], 3),
            "min_mu_1MHz_12GHz": round(sp_sum["min_mu"], 3),
            "min_mu_freq_mhz": sp_sum.get("min_mu_freq_mhz"),
            "min_K_ge500mhz_direct_EM": round(sp_sum.get("min_K_ge500mhz", sp_sum["min_K"]), 3),
            "min_mu_ge500mhz_direct_EM": round(sp_sum.get("min_mu_ge500mhz", sp_sum["min_mu"]), 3),
            "min_mu_ge500mhz_freq_mhz": sp_sum.get("min_mu_ge500mhz_freq_mhz"),
            "uncond_stable": sp_sum["uncond_stable"],
            "lin_gain_fmid_dB": round(pw_sum["lin_gain_dB"], 2),
            "P1dB_fmid_dBm": round(pw_sum["P1dB_dBm"], 2) if pw_sum["P1dB_dBm"] is not None else None,
        },
        "curves": {
            "f_eval_ghz": f_eval_ghz.tolist(),
            "pred_pae_avs": p_pae_avs.tolist(),
            "l3_pae_avs": l3_pae_avs.tolist(),
            "pred_pout": p_pout.tolist(),
            "l3_pout": l3_pout.tolist(),
            "pred_s11": p_s11.tolist(),
            "l3_s11": l3_s11.tolist(),
        },
    }
    (out_dir / "v5_gap_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 绘制单组 6 宫格图
    fig = plt.figure(figsize=(16.0, 9.2), dpi=150)
    gs = fig.add_gridspec(2, 3, hspace=0.34, wspace=0.28)
    gs_lay = gs[0, 0].subgridspec(1, 2, wspace=0.18)
    draw_pixel_layout(fig.add_subplot(gs_lay[0, 0]), best_imn[0], title=f"v5 IMN ({best_imn[0].mean()*100:.0f}% Cu)\nFund VecMAE={report['em_gap']['imn_fund_vec_mae']:.3f}")
    draw_pixel_layout(fig.add_subplot(gs_lay[0, 1]), best_omn[0], title=f"v5 OMN ({best_omn[0].mean()*100:.0f}% Cu)\nFund VecMAE={report['em_gap']['omn_fund_vec_mae']:.3f}")

    ax = fig.add_subplot(gs[0, 1])
    mp = (freq_em_ghz >= 1.0) & (freq_em_ghz <= 7.0)
    fp = freq_em_ghz[mp]
    def db_s(a, c):
        return 20.0 * np.log10(np.maximum(np.hypot(a[mp, c], a[mp, c + 1]), 1e-4))
    ax.plot(fp, db_s(real_s["s_omn"], 0), "b-", lw=1.8, label="OMN |S11| ADS Real")
    ax.plot(fp, db_s(best_det["s_omn_full"][0], 0), "b--", lw=1.4, label="OMN |S11| v5 Pred")
    ax.plot(fp, db_s(real_s["s_omn"], 2), "g-", lw=1.8, label="OMN |S21| ADS Real")
    ax.plot(fp, db_s(best_det["s_omn_full"][0], 2), "g--", lw=1.4, label="OMN |S21| v5 Pred")
    ax.plot(fp, db_s(real_s["s_imn"], 2), "r-", lw=1.5, label="IMN |S21| ADS Real")
    ax.plot(fp, db_s(best_det["s_imn_full"][0], 2), "r:", lw=1.6, label="IMN |S21| v5 Pred")
    ax.axvspan(f_lo, f_hi, color="#fef08a", alpha=0.35)
    ax.axvspan(2 * f_lo, 2 * f_hi, color="#e0e7ff", alpha=0.35)
    ax.set_title("Passive EM: v5-TopoRing Ensemble vs ADS Momentum")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_ylim(-28, 1.5)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=6.8, ncol=2, loc="lower left")

    ax = fig.add_subplot(gs[0, 2])
    ax.fill_between(f_eval_ghz, p_pae_avs - best_det["pae_avs_std_curve"][0], p_pae_avs + best_det["pae_avs_std_curve"][0], color="#2563eb", alpha=0.16)
    ax.plot(f_eval_ghz, p_pae_avs, "b--o", lw=1.8, ms=5, label=f"v5 Model Pred (avg {p_pae_avs.mean():.1f}%)")
    ax.plot(f_eval_ghz, l1_pae_avs, "c:^", lw=1.4, ms=4.5, label=f"ADS SurrEM+RealBias (MAE {report['gap_vs_real_pcb_L3']['active_plus_realbias_cascade_MAE (L1 vs Model)']['PAE_avs_pct']:.2f}%)")
    ax.plot(f_eval_ghz, l3_pae_avs, "r-D", lw=2.0, ms=5, label=f"ADS RealEM+RealBias (MAE {report['gap_vs_real_pcb_L3']['end_to_end_real_pcb_MAE (L3 vs Model)']['PAE_avs_pct']:.2f}%)")
    ax.set_title(f"System PAE_avs (%) | Pavs={pavs_dbm:.1f} dBm")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("PAE_avs (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.2, loc="lower left")

    ax = fig.add_subplot(gs[1, 0])
    ax.plot(f_eval_ghz, p_pout, "b--o", lw=1.8, ms=5, label="Pout v5 Model Pred")
    ax.plot(f_eval_ghz, l3_pout, "r-D", lw=2.0, ms=5, label=f"Pout ADS Real PCB (MAE {report['gap_vs_real_pcb_L3']['end_to_end_real_pcb_MAE (L3 vs Model)']['Pout_dB']:.2f} dB)")
    ax.axhline(spec["pout_min_dbm"], color="k", ls=":", lw=1.3, label=f"Random Spec >= {spec['pout_min_dbm']:.1f} dBm")
    ax.set_title("Output Power Pout (dBm)")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Pout (dBm)")
    ax.set_ylim(min(39.0, float(min(p_pout.min(), l3_pout.min())) - 0.5), max(42.6, float(max(p_pout.max(), l3_pout.max())) + 0.4))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.3, loc="lower left")

    ax = fig.add_subplot(gs[1, 1])
    ax.plot(f_eval_ghz, p_s11, "b--o", lw=1.8, ms=5, label="LS |S11| v5 Model Pred")
    ax.plot(f_eval_ghz, l3_s11, "r-D", lw=2.0, ms=5, label=f"LS |S11| ADS Real PCB (MAE {report['gap_vs_real_pcb_L3']['end_to_end_real_pcb_MAE (L3 vs Model)']['S11_LS_dB']:.2f} dB)")
    ax.axhline(spec["s11_max_db"], color="k", ls=":", lw=1.3, label=f"Random Spec <= {spec['s11_max_db']:.1f} dB")
    ax.set_title(f"Large-Signal |S11| (dB) | K>={sp_sum['min_K']:.2f}, mu>={sp_sum['min_mu']:.2f}")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("|S11| (dB)")
    ax.set_ylim(-26, 0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.3, loc="lower left")

    # (6) 若存在旧版 Seed=294959 基准，画直接优化前后误差缩减对比柱状图；否则画三项关键 MAE
    ax = fig.add_subplot(gs[1, 2])
    old_rep_path = HERE / "random_pa_bridge_demo" / "gap_comparison_report.json"
    if seed == 294959 and old_rep_path.exists():
        old = json.loads(old_rep_path.read_text(encoding="utf-8"))
        old_e = old["circuit_gap_decomposition"]["end_to_end_real_pcb_MAE (L3 vs Model)"]
        new_e = report["gap_vs_real_pcb_L3"]["end_to_end_real_pcb_MAE (L3 vs Model)"]
        labels = ["IMN Fund\nVecMAE (x10)", "PAE_avs\nMAE (%)", "Pout\nMAE (x5 dB)", "|S11_LS|\nMAE (dB)"]
        v_old = [old["em_surrogate_gap"]["imn_vec_mae_fund"] * 10.0, old_e["PAE_avs_pct"], old_e["Pout_dB"] * 5.0, old_e["S11_LS_dB"]]
        v_new = [report["em_gap"]["imn_fund_vec_mae"] * 10.0, new_e["PAE_avs_pct"], new_e["Pout_dB"] * 5.0, new_e["S11_LS_dB"]]
        txt_old = [f"{old['em_surrogate_gap']['imn_vec_mae_fund']:.3f}", f"{old_e['PAE_avs_pct']:.2f}%", f"{old_e['Pout_dB']:.2f}dB", f"{old_e['S11_LS_dB']:.2f}dB"]
        txt_new = [f"{report['em_gap']['imn_fund_vec_mae']:.3f}", f"{new_e['PAE_avs_pct']:.2f}%", f"{new_e['Pout_dB']:.2f}dB", f"{new_e['S11_LS_dB']:.2f}dB"]
        x = np.arange(len(labels))
        b1 = ax.bar(x - 0.19, v_old, width=0.36, color="#94a3b8", label="Before (v4 + IdealBias)")
        b2 = ax.bar(x + 0.19, v_new, width=0.36, color="#16a34a", label="After (v5-TopoRing + RealBias + LCB)")
        for r1, t1 in zip(b1, txt_old):
            ax.text(r1.get_x() + r1.get_width() / 2, r1.get_height() + 0.08, t1, ha="center", va="bottom", fontsize=7.2, color="#475569")
        for r2, t2 in zip(b2, txt_new):
            ax.text(r2.get_x() + r2.get_width() / 2, r2.get_height() + 0.08, t2, ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#15803d")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.6)
        ax.set_ylim(0, max(max(v_old), max(v_new)) * 1.28 + 0.3)
        ax.set_title("Before vs After Optimization (Same Seed=294959)")
        ax.legend(fontsize=7.3, loc="upper right")
    else:
        new_e = report["gap_vs_real_pcb_L3"]["end_to_end_real_pcb_MAE (L3 vs Model)"]
        act_e = report["gap_vs_real_pcb_L3"]["active_plus_realbias_cascade_MAE (L1 vs Model)"]
        labels = ["Active+Bias\nPAE (%)", "End2End\nPAE (%)", "End2End\nPout (x5 dB)", "End2End\n|S11| (dB)"]
        vals = [act_e["PAE_avs_pct"], new_e["PAE_avs_pct"], new_e["Pout_dB"] * 5.0, new_e["S11_LS_dB"]]
        txts = [f"{act_e['PAE_avs_pct']:.2f}%", f"{new_e['PAE_avs_pct']:.2f}%", f"{new_e['Pout_dB']:.2f}dB", f"{new_e['S11_LS_dB']:.2f}dB"]
        x = np.arange(len(labels))
        bars = ax.bar(x, vals, width=0.5, color=["#0ea5e9", "#16a34a", "#ea580c", "#7c3aed"])
        for rb, tb in zip(bars, txts):
            ax.text(rb.get_x() + rb.get_width() / 2, rb.get_height() + 0.06, tb, ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.8)
        ax.set_ylim(0, max(vals) * 1.3 + 0.4)
        ax.set_title("End-to-End Real PCB Gap (Unseen Random Spec)")
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        f"Upgraded v5-TopoRing + RealBiasCascade + LCB Risk Guard vs ADS-Bridge {bridge.VERSION} (Seed={seed}, {f_lo:.3f}-{f_hi:.3f} GHz)",
        fontsize=12.0,
        fontweight="bold",
    )
    plt.savefig(out_dir / "v5_model_vs_ads_gap_report.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[DONE Seed={seed}] 报告 -> {out_dir / 'v5_model_vs_ads_gap_report.png'}", flush=True)
    print(json.dumps(report["gap_vs_real_pcb_L3"], indent=2, ensure_ascii=False), flush=True)
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="*", default=[294959])
    parser.add_argument("--add-fresh-random", action="store_true", help="额外实时真随机抽取 1 组全新未见 PA 指标复测")
    parser.add_argument("--ga-gens", type=int, default=95)
    parser.add_argument("--out-root", type=Path, default=HERE / "random_pa_v5_benchmark")
    parser.add_argument("--use-old-models", action="store_true", help="显式回退至旧版未校准模型")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if (not args.use_old_models) and (HERE / "surrogate_ensemble_v5_losscalib.pt").exists() and (HERE / "surrogate_ensemble_v3_losscalib.pt").exists():
        # 双通道配置：v5_losscalib + v3_losscalib 负责零假损耗中心预测，全部 5 架构 15 模型共同担任 OOD 风险守卫！
        em_specs = [
            ("v5_losscalib", HERE / "surrogate_ensemble_v5_losscalib.pt"),
            ("v3_losscalib", HERE / "surrogate_ensemble_v3_losscalib.pt"),
            ("v4_rational", HERE / "surrogate_ensemble_v4_rational.pt"),
            ("v4_cayley", HERE / "surrogate_ensemble_v4_cayley.pt"),
            ("v2_base", HERE / "surrogate_ensemble.pt"),
        ]
    else:
        em_specs = [
            ("v5_toporing", HERE / "surrogate_ensemble_v5_toporing.pt"),
            ("v3_r3", HERE / "surrogate_ensemble_v3_r3.pt"),
            ("v4_rational", HERE / "surrogate_ensemble_v4_rational.pt"),
            ("v4_cayley", HERE / "surrogate_ensemble_v4_cayley.pt"),
            ("v2_base", HERE / "surrogate_ensemble.pt"),
        ]
    em_families = []
    sim_freqs_hz = None
    for name, ck in em_specs:
        if ck.exists():
            ms, fhz = load_em_family(ck, device)
            em_families.append((name, ms))
            sim_freqs_hz = fhz
            print(f"[Load EM] {name}: {len(ms)} models from {ck.name}", flush=True)

    pa_ckpt = torch.load(HERE / "full_pa" / "full_pa_active_surrogate.pt", map_location="cpu", weights_only=True)
    pa_models = []
    for sd in pa_ckpt["models_state_dict"]:
        m = FullPAActiveSurrogate(in_dim=int(pa_ckpt["in_dim"]), hidden=int(pa_ckpt["hidden"]), n_blocks=int(pa_ckpt["n_blocks"])).to(device)
        m.load_state_dict(sd)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        pa_models.append(m)

    seeds = list(args.seeds)
    if args.add_fresh_random:
        seeds.append(int(secrets.randbelow(800000) + 100000))

    all_reports = {}
    for sd in seeds:
        if sd == 294959 and (HERE / "random_pa_bridge_demo" / "random_spec.json").exists():
            spec = json.loads((HERE / "random_pa_bridge_demo" / "random_spec.json").read_text(encoding="utf-8"))
        else:
            spec = sample_random_pa_spec(sd)
        rep = run_one_end_to_end_benchmark(spec, args.out_root / f"seed_{sd}", em_families, pa_models, sim_freqs_hz, ga_gens=args.ga_gens)
        all_reports[str(sd)] = rep

    (args.out_root / "benchmark_all_summary.json").write_text(
        json.dumps(all_reports, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
