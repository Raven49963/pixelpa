# -*- coding: utf-8 -*-
r"""
50 Ω 匹配至牵引最优输入/输出阻抗 (Zs_opt, ZL_opt) + 单级 PA 全带效率 > 60% 端到端预测与 ADS-Bridge 2.3.5 签核！

全流程（含实时防 bug 物理校验）：
  1. 提取精确 Source-Pull / Load-Pull 牵引最优输入输出阻抗轨迹 Zs_opt(f), ZL_opt(f) (2.000-2.625 GHz, 625 MHz 宽带)；
  2. 用 5 架构 15 模型 Meta-Ensemble (v5-TopoRing + v3-R3 + v4-Rational + v4-Cayley + v2) +
     RealBiasCascadeLayer (含真实 0402 E12 预匹配电容 C_pre 与真实 E12 漏极扼流圈 L_dchk 寄生) +
     升级版全频段 LCB 风险守卫（同时惩罚 IMN f0/2f0 与 OMN f0/2f0 + 端到端 PAE/Pout/S11 方差，封堵 5.9 GHz 2f0 盲区！）
     联合优化 8×8 IMN + C_pre + 8×8 OMN + L_dchk + Pavs，目标：
       - 50 Ω -> Zs_opt 输入匹配：|S11_PA| <= -10 dB 且贴近 Smith 圆图牵引点 Zs_opt(f)
       - 50 Ω -> ZL_opt 输出匹配：贴近 Smith 圆图牵引点 ZL_opt(f) 且 2f0 |S11| >= 0.88
       - 单级 PA 全频段每一个频点 PAE_avs > 60%（代理按 >=63% 留安全裕量！）、Pout >= 40.5 dBm、Gain_T >= 12 dB
  3. 通过 ADS-Bridge 2.3.5 全自动验证（全部网表 ERC 0 errors！零理想 Bias-Tee！）：
       - 建原生 ADS 2026 工作区、画 IMN/OMN 版图、导 GDSII
       - 跑真实 ADS Momentum AFS 获取 IMN/OMN 物理真值 .s2p
       - 实测真实 IMN+C_pre+GateBias 与 OMN+DrainBias 呈现给晶体管的精确阻抗 Zs_eff(f), ZL_eff(f)（校验 RealBiasCascadeLayer 解析精度！）
       - 跑 L1 (代理EM+真实偏置)、L3 (真实EM+真实偏置 PCB 整机) HB 扫频 + 1MHz-12GHz 稳定性 + 功率压缩 P1dB/P3dB + 原生 .dds 报表
       - 绘 6 宫格总图（含双 Smith 圆图牵引阻抗匹配轨迹 + >60% PAE 曲线对比 + 模型 vs ADS 误差分析）！
"""

from argparse import ArgumentParser
import csv
import json
import os
from pathlib import Path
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
from random_pa_v5_optimized import load_em_family
from random_pa_ads_bridge_verify import (
    complex_vec_mae,
    mask_to_bridge_layout_shapes,
    run_momentum_em_via_ads_python,
)

# 标准 E12 贴片元件候选库 (0402 RF 陶瓷电容 & 绕线扼流圈)
E12_CPRE_PF = [0.0, 0.8, 1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8]
E12_LDCHK_NH = [10.0, 12.0, 15.0, 18.0, 22.0]
Z0 = 50.0


def z_to_gamma(z: np.ndarray | complex) -> np.ndarray | complex:
    return (z - Z0) / (z + Z0)


def gamma_to_z(g: np.ndarray | complex) -> np.ndarray | complex:
    return Z0 * (1.0 + g) / (1.0 - g)


def extract_pulled_targets(f_eval_ghz: np.ndarray, out_dir: Path) -> dict:
    """
    结合 Phase-1 ADS Load-Pull (target_zopt.csv) 与 7,942 点真实双端口 HB 牵引数据 (full_pa_hb_points.csv)，
    提取平滑且物理可实现的牵引最优输入阻抗 Zs_opt(f) 与输出阻抗 ZL_opt(f) 及牵引效率天花板！
    """
    # 1) 读取 Phase-1 精确 Load-Pull 基波目标 (2.0 / 2.5 / 3.0 GHz) 并线性插值
    lp_rows = list(csv.DictReader(open(PIXELS_ROOT.parent / "target_zopt.csv", encoding="utf-8")))
    lp_f, lp_zr, lp_zi = [], [], []
    for r in lp_rows:
        if r["Type"].strip() == "fundamental":
            lp_f.append(float(r["Freq_Hz"]) / 1e9)
            lp_zr.append(float(r["Zopt_re"]))
            lp_zi.append(float(r["Zopt_im"]))
    zl_re = np.interp(f_eval_ghz, lp_f, lp_zr)
    zl_im = np.interp(f_eval_ghz, lp_f, lp_zi)
    zl_opt = zl_re + 1j * zl_im
    gl_opt = z_to_gamma(zl_opt)

    # 2) 从 7,942 点真实大信号 HB 牵引库提取每个频点的最优共轭输入阻抗 Zs_opt = conj(Zin) 与牵引天花板
    hb_rows = list(csv.DictReader(open(HERE / "full_pa" / "full_pa_hb_points.csv", encoding="utf-8")))
    f_hb = np.array([float(r["Freq_Hz"]) / 1e9 for r in hb_rows])
    pdel = np.array([float(r["Pdel_dBm"]) for r in hb_rows])
    pae = np.array([float(r["PAE_avs"]) for r in hb_rows])
    gin = np.array([complex(float(r["Gin_re"]), float(r["Gin_im"])) for r in hb_rows])
    pavs = np.array([float(r["Pavs_dBm"]) for r in hb_rows])

    zs_re_raw, zs_im_raw, ceil_pae, ceil_pout, ceil_pavs = [], [], [], [], []
    for f0 in f_eval_ghz:
        m = (np.abs(f_hb - f0) <= 0.065) & (pdel >= 40.5) & (pae >= 65.0)
        if not np.any(m):
            m = (np.abs(f_hb - f0) <= 0.075) & (pdel >= 40.0)
        idxs = np.where(m)[0]
        top_k = idxs[np.argsort(-pae[idxs])[:8]]
        # 高 PAE 区的共轭输入阻抗均值（平滑、物理一致）
        g_conj_mean = np.mean(np.conj(gin[top_k]))
        z_s = gamma_to_z(g_conj_mean)
        best_i = top_k[0]
        zs_re_raw.append(float(z_s.real))
        zs_im_raw.append(float(z_s.imag))
        ceil_pae.append(float(pae[best_i]))
        ceil_pout.append(float(pdel[best_i]))
        ceil_pavs.append(float(pavs[best_i]))

    # 轻度二次多项式平滑 Zs_opt(f)，得到干净物理轨迹
    poly_r = np.poly1d(np.polyfit(f_eval_ghz, zs_re_raw, deg=2))
    poly_i = np.poly1d(np.polyfit(f_eval_ghz, zs_im_raw, deg=2))
    zs_opt = poly_r(f_eval_ghz) + 1j * poly_i(f_eval_ghz)
    gs_opt = z_to_gamma(zs_opt)

    csv_fp = out_dir / "pulled_zs_zl_targets.csv"
    with open(csv_fp, "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["Freq_GHz", "Zs_opt_re", "Zs_opt_im", "Gs_opt_re", "Gs_opt_im", "ZL_opt_re", "ZL_opt_im", "GL_opt_re", "GL_opt_im", "Pulled_PAE_avs_ceil", "Pulled_Pout_dBm"])
        for i, f0 in enumerate(f_eval_ghz):
            w.writerow([
                f"{f0:.3f}", f"{zs_opt[i].real:.3f}", f"{zs_opt[i].imag:.3f}",
                f"{gs_opt[i].real:.5f}", f"{gs_opt[i].imag:.5f}",
                f"{zl_opt[i].real:.3f}", f"{zl_opt[i].imag:.3f}",
                f"{gl_opt[i].real:.5f}", f"{gl_opt[i].imag:.5f}",
                f"{ceil_pae[i]:.2f}", f"{ceil_pout[i]:.2f}",
            ])
    print(f"[Pulled Targets] 已提取 2.000~{f_eval_ghz[-1]:.3f} GHz 牵引最优输入/输出阻抗 -> {csv_fp}", flush=True)
    for i, f0 in enumerate(f_eval_ghz):
        print(
            f"  {f0:.3f} GHz | Zs_opt={zs_opt[i].real:5.2f}{zs_opt[i].imag:+6.2f}j Ω (|Gs|={abs(gs_opt[i]):.3f}) | "
            f"ZL_opt={zl_opt[i].real:5.2f}{zl_opt[i].imag:+6.2f}j Ω (|GL|={abs(gl_opt[i]):.3f}) | Pulled PAE_ceil={ceil_pae[i]:.1f}%",
            flush=True,
        )
    return {
        "f_eval_ghz": f_eval_ghz,
        "zs_opt": zs_opt,
        "gs_opt": gs_opt,
        "zl_opt": zl_opt,
        "gl_opt": gl_opt,
        "ceil_pae": np.asarray(ceil_pae),
        "ceil_pout": np.asarray(ceil_pout),
    }


class PulledPA60Evaluator:
    """
    50 Ω -> 牵引最优输入/输出阻抗 + 单级 PA >60% 效率联合评估器：
      - 精确级联真实贴片预匹配电容 C_pre (0402 ESR/ESL) + 100 pF 隔直 + 真实栅极偏置
      - 精确级联真实 E12 漏极扼流圈 L_dchk (含 SRF/ESR) + 100 pF 隔直 + 旁路网络
      - 全频段 (f0 + 2f0) IMN/OMN 认识论不确定度 + 跨架构端到端 PAE/Pout/S11 方差 LCB 风险守卫！
    """

    def __init__(
        self,
        em_families: list,
        pa_models: list,
        sim_freqs_hz: np.ndarray,
        targets: dict,
        use_tta: bool = True,
        center_family_names: tuple[str, ...] | None = ("v5_losscalib", "v3_losscalib"),
    ):
        self.em_families = em_families
        self.pa_models = pa_models
        self.device = next(em_families[0][1][0].parameters()).device
        self.sim_freqs_hz = sim_freqs_hz
        self.f_eval_ghz = targets["f_eval_ghz"]
        self.use_tta = use_tta
        if center_family_names is not None and any(fn in center_family_names for fn, _ in em_families):
            self.center_family_names = set(center_family_names)
        else:
            self.center_family_names = {fn for fn, _ in em_families}

        self.gs_opt_t = torch.tensor(targets["gs_opt"], dtype=torch.complex64, device=self.device)
        self.gl_opt_t = torch.tensor(targets["gl_opt"], dtype=torch.complex64, device=self.device)

        f_t = torch.tensor(sim_freqs_hz, dtype=torch.float32, device=self.device)
        # 预计算所有标准 E12 贴片值的精确二端口偏置/预匹配 S 矩阵查表 (N_cpre, F, 2, 2) 与 (N_ld, F, 2, 2)
        self.gblock_table = torch.stack([real_gate_bias_block_s(f_t, {"c_pre_pf": c}) for c in E12_CPRE_PF], dim=0)
        self.dblock_table = torch.stack([real_drain_bias_block_s(f_t, {"l_dchk": ld * 1e-9}) for ld in E12_LDCHK_NH], dim=0)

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
    def _eval_one_em_pair(
        self,
        s_imn_raw: torch.Tensor,
        s_omn_raw: torch.Tensor,
        cpre_idx_t: torch.Tensor,
        ld_idx_t: torch.Tensor,
        pavs_gen_t: torch.Tensor,
    ):
        from real_bias_cascade import cascade_2port_s, s2x2_to_s6_real, s6_to_s2x2_complex

        # 逐个体按其专属 (C_pre, L_dchk) 索引批量级联！
        gb = self.gblock_table[cpre_idx_t]  # (B, F, 2, 2)
        db = self.dblock_table[ld_idx_t]    # (B, F, 2, 2)
        s_imn = s2x2_to_s6_real(cascade_2port_s(s6_to_s2x2_complex(s_imn_raw), gb))
        s_omn = s2x2_to_s6_real(cascade_2port_s(db, s6_to_s2x2_complex(s_omn_raw)))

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

        gs1_c = torch.complex(gs1_r, gs1_i)
        gl1_c = torch.complex(gl1_r, gl1_i)
        gs_err = torch.abs(gs1_c - self.gs_opt_t.unsqueeze(0))
        gl_err = torch.abs(gl1_c - self.gl_opt_t.unsqueeze(0))

        return {
            "PAE_pct": ms["PAE_pct"].mean(dim=0),
            "PAE_avs_pct": ms["PAE_avs_pct"].mean(dim=0),
            "DE_pct": ms["DE_pct"].mean(dim=0),
            "Pout_dBm": ms["Pout_dBm"].mean(dim=0),
            "Gain_T_dB": ms["Gain_T_dB"].mean(dim=0),
            "S11_PA_dB": ms["S11_PA_dB"].mean(dim=0),
            "gs1_c": gs1_c,
            "gl1_c": gl1_c,
            "gs_err": gs_err,
            "gl_err": gl_err,
            "g_av_imn": g_av_imn,
            "eta_omn": eta_omn,
            "s22i_mag": torch.sqrt(s22i_m2 + 1e-8),
            "s11o_mag": torch.sqrt(s11o_m2 + 1e-8),
            "s_imn_eff": s_imn,
            "s_omn_eff": s_omn,
        }

    @torch.no_grad()
    def evaluate_batch(
        self,
        imn_np: np.ndarray,
        omn_np: np.ndarray,
        cpre_idx_np: np.ndarray,
        ld_idx_np: np.ndarray,
        pavs_np: np.ndarray,
        member_wise_risk: bool = True,
        return_full_s: bool = False,
    ):
        x_imn = torch.from_numpy(imn_np.astype(np.float32)).to(self.device)
        x_omn = torch.from_numpy(omn_np.astype(np.float32)).to(self.device)
        cpre_t = torch.tensor(cpre_idx_np, dtype=torch.long, device=self.device)
        ld_t = torch.tensor(ld_idx_np, dtype=torch.long, device=self.device)
        b = len(imn_np)
        k = len(self.f_eval_ghz)
        pavs_t = torch.tensor(pavs_np, dtype=torch.float32, device=self.device).view(b, 1).expand(b, k)

        fam_imn, fam_omn, all_imn, all_omn, ctr_imn, ctr_omn = [], [], [], [], [], []
        for fn, ms in self.em_families:
            pi = torch.stack([predict_single_tta_energy(m, x_imn, use_tta=self.use_tta) for m in ms], dim=0)
            po = torch.stack([predict_single_tta_energy(m, x_omn, use_tta=self.use_tta) for m in ms], dim=0)
            fam_imn.append(energy_preserving_s_aggregate(pi))
            fam_omn.append(energy_preserving_s_aggregate(po))
            all_imn.append(pi)
            all_omn.append(po)
            if fn in self.center_family_names:
                ctr_imn.append(pi)
                ctr_omn.append(po)

        s_imn_cat = torch.cat(all_imn, dim=0)
        s_omn_cat = torch.cat(all_omn, dim=0)
        s_imn_mean = energy_preserving_s_aggregate(torch.cat(ctr_imn, dim=0))
        s_omn_mean = energy_preserving_s_aggregate(torch.cat(ctr_omn, dim=0))
        s_imn_std = s_imn_cat.std(dim=0, unbiased=False)
        s_omn_std = s_omn_cat.std(dim=0, unbiased=False)

        # 统一中心预测曲线与导出 .s2p 路径：中心曲线严格由最终保能量聚合 S 参数计算！
        base_o = self._eval_one_em_pair(s_imn_mean, s_omn_mean, cpre_t, ld_t, pavs_t)
        pae, pae_avs, de = base_o["PAE_pct"], base_o["PAE_avs_pct"], base_o["DE_pct"]
        pout, gt, s11_db = base_o["Pout_dBm"], base_o["Gain_T_dB"], base_o["S11_PA_dB"]
        if member_wise_risk and len(fam_imn) >= 2:
            # 成员家族分布严格仅用于端到端不确定度估计与 LCB 风险惩罚
            fouts = [self._eval_one_em_pair(si, so, cpre_t, ld_t, pavs_t) for si, so in zip(fam_imn, fam_omn)]
            pae_avs_std = torch.stack([o["PAE_avs_pct"] for o in fouts], dim=0).std(dim=0, unbiased=False)
            pout_std = torch.stack([o["Pout_dBm"] for o in fouts], dim=0).std(dim=0, unbiased=False)
            s11_std = torch.stack([o["S11_PA_dB"] for o in fouts], dim=0).std(dim=0, unbiased=False)
        else:
            pae_avs_std = torch.zeros_like(pae_avs)
            pout_std = torch.zeros_like(pout)
            s11_std = torch.zeros_like(s11_db)

        min_pae_avs = pae_avs.min(dim=1).values
        avg_pae_avs = pae_avs.mean(dim=1)
        min_pout = pout.min(dim=1).values
        min_gt = gt.min(dim=1).values
        max_s11_db = s11_db.max(dim=1).values
        mean_gs_err = base_o["gs_err"].mean(dim=1)
        mean_gl_err = base_o["gl_err"].mean(dim=1)

        s2_band = base_o["s_omn_eff"][:, self.band_2f0_idx, :]
        s2_mag = torch.sqrt(s2_band[..., 0] ** 2 + s2_band[..., 1] ** 2 + 1e-8)
        harm_2f0_min = s2_mag.min(dim=1).values

        # 严格硬约束：
        # 1) 单级 PA 全带每一频点 PAE_avs >= 63.0% (给实测留足 >60% 裕量!)
        # 2) 50Ω -> Zs_opt 输入回损 |S11_PA| <= -10.5 dB + Smith 牵引阻抗距离最小化
        # 3) 50Ω -> ZL_opt 输出牵引阻抗距离最小化 + 二次谐波阻带 >= 0.88
        # 4) 补上 IMN 2f0 不确定度惩罚，彻底堵死 5.9 GHz 谐波尖峰盲区！
        pae60_pen = 16.0 * torch.relu(63.0 - min_pae_avs) + 6.0 * torch.relu(63.0 - pae_avs).mean(dim=1)
        s11_pen = 5.5 * torch.relu(max_s11_db - (-10.5)) + 2.5 * torch.relu(s11_db - (-11.0)).mean(dim=1)
        pout_pen = 16.0 * torch.relu(40.5 - min_pout) + 5.0 * torch.relu(40.5 - pout).mean(dim=1)
        gt_pen = 5.0 * torch.relu(12.0 - min_gt)
        z_match_pen = 18.0 * mean_gs_err + 18.0 * mean_gl_err
        harm_pen = 12.0 * torch.relu(0.88 - harm_2f0_min)
        eta_pen = 35.0 * (torch.relu(0.84 - base_o["g_av_imn"].min(dim=1).values) + torch.relu(0.90 - base_o["eta_omn"].min(dim=1).values))
        edge_pen = 20.0 * (torch.relu(base_o["s22i_mag"].max(dim=1).values - 0.85) + torch.relu(base_o["s11o_mag"].max(dim=1).values - 0.85))

        # 升级版全频段 LCB 风险守卫 (IMN f0 + IMN 2f0 + OMN f0 + OMN 2f0 + 端到端 std!)
        unc_imn_1 = self._interp(s_imn_std, "1").mean(dim=(1, 2))
        unc_imn_2 = self._interp(s_imn_std, "2").mean(dim=(1, 2))
        unc_omn_1 = self._interp(s_omn_std, "1").mean(dim=(1, 2))
        unc_omn_2 = self._interp(s_omn_std, "2").mean(dim=(1, 2))
        risk_pen = (
            2.6 * pae_avs_std.mean(dim=1)
            + 1.4 * pae_avs_std.max(dim=1).values
            + 10.0 * pout_std.mean(dim=1)
            + 1.6 * s11_std.mean(dim=1)
            + 55.0 * (2.2 * unc_imn_1 + 1.1 * unc_imn_2 + 1.2 * unc_omn_1 + 0.8 * unc_omn_2)
        )

        score = 0.65 * min_pae_avs + 0.35 * avg_pae_avs + 0.30 * min_gt
        lcb_pae_score = score - z_match_pen - eta_pen - edge_pen - risk_pen
        fitness = -lcb_pae_score + pae60_pen + s11_pen + pout_pen + gt_pen + harm_pen

        out = {
            "fitness": fitness.cpu().numpy(),
            "lcb_pae_score": lcb_pae_score.cpu().numpy(),
            "min_PAE_avs": min_pae_avs.cpu().numpy(),
            "avg_PAE_avs": avg_pae_avs.cpu().numpy(),
            "min_PAE_PA": pae.min(dim=1).values.cpu().numpy(),
            "avg_PAE_PA": pae.mean(dim=1).cpu().numpy(),
            "avg_DE": de.mean(dim=1).cpu().numpy(),
            "min_Pout": min_pout.cpu().numpy(),
            "min_Gain_T": min_gt.cpu().numpy(),
            "max_S11_dB": max_s11_db.cpu().numpy(),
            "mean_gs_err": mean_gs_err.cpu().numpy(),
            "mean_gl_err": mean_gl_err.cpu().numpy(),
            "harm_2f0_min": harm_2f0_min.cpu().numpy(),
            "pae_e2e_std": pae_avs_std.mean(dim=1).cpu().numpy(),
            "pae_avs_curve": pae_avs.cpu().numpy(),
            "pae_avs_std_curve": pae_avs_std.cpu().numpy(),
            "pae_pa_curve": pae.cpu().numpy(),
            "de_curve": de.cpu().numpy(),
            "pout_curve": pout.cpu().numpy(),
            "gt_curve": gt.cpu().numpy(),
            "s11_db_curve": s11_db.cpu().numpy(),
            "gs1_c": base_o["gs1_c"].cpu().numpy(),
            "gl1_c": base_o["gl1_c"].cpu().numpy(),
        }
        if return_full_s:
            out["s_imn_full"] = s_imn_mean.cpu().numpy()
            out["s_omn_full"] = s_omn_mean.cpu().numpy()
            out["s_imn_eff_full"] = base_o["s_imn_eff"].cpu().numpy()
            out["s_omn_eff_full"] = base_o["s_omn_eff"].cpu().numpy()
        return fitness.cpu().numpy(), out


def _real_pa60_circuit_body(imn_s2p: Path, omn_s2p: Path, c_pre_pf: float, l_dchk_nh: float, save_dc_currents: bool = True) -> str:
    imn_str = str(imn_s2p.resolve()).replace("\\", "/")
    omn_str = str(omn_s2p.resolve()).replace("\\", "/")
    dc_g = "Short:Is_g vbiasg n_gbus Mode=0 SaveCurrent=yes\n" if save_dc_currents else "Short:Is_g vbiasg n_gbus Mode=0\n"
    dc_d = "Short:Is_d vbiasd n_dbus Mode=0 SaveCurrent=yes\n" if save_dc_currents else "Short:Is_d vbiasd n_dbus Mode=0\n"
    cpre_block = ""
    if c_pre_pf > 1e-6:
        cpre_block = (
            f"; 真实 0402 E12 预匹配贴片电容 C_pre={c_pre_pf:g} pF (含 0.15 Ohm ESR + 0.25 nH ESL)\n"
            f"R:Rcpre imn_out n_cp1 R=0.15 Ohm Noise=yes\n"
            f"L:Lcpre n_cp1 n_cp2 L=0.25 nH\n"
            f"C:Cpre n_cp2 0 C={c_pre_pf:g} pF\n"
        )
    return f'''#uselib "CG2H40010F" , "Packaged_lib_CG2H40010F_schematic"
"Packaged_lib_CG2H40010F_schematic":DUT gate drain 0 RTH=8.0 TBASE=25 VDN=28
R:Rg gin gate R=5 Ohm Noise=yes
C:Csh gin n_rc C=2.2 nF
R:Rsh n_rc 0 R=22 Ohm Noise=yes
V_Source:VG vbiasg 0 Type="V_DC" Vdc=-2.637330 V SaveCurrent=1
{dc_g}R:Rgbus n_gbus v_gbyp R=10 Ohm Noise=yes
C:Cgbyp v_gbyp 0 C=22 pF
L:Lgchk v_gbyp n_g1 L=22 nH
R:Rgdmp n_g1 gin R=10 Ohm Noise=yes
SnP:IMN rfin imn_out 0 NumPorts=2 File="{imn_str}" Type="touchstone" InterpMode="linear" InterpDom="ri" ExtrapMode="constant"
{cpre_block}C:Cinblk imn_out gin C=100 pF
V_Source:VD vbiasd 0 Type="V_DC" Vdc=28 V SaveCurrent=1
{dc_d}L:Ldbus n_dbus v_dbyp L=200 nH
R:Rdbyp v_dbyp n_db1 R=0.25 Ohm Noise=yes
L:Ldbyp n_db1 n_db2 L=0.25 nH
C:Cdbyp n_db2 0 C=22 pF
R:Rdchk drain n_dc1 R=0.35 Ohm Noise=yes
L:Ldchk n_dc1 v_dbyp L={l_dchk_nh:g} nH
C:Cdpar drain v_dbyp C=0.06 pF
C:Coutblk drain omn_in C=100 pF
SnP:OMN omn_in rfout 0 NumPorts=2 File="{omn_str}" Type="touchstone" InterpMode="linear" InterpDom="ri" ExtrapMode="constant"
'''


def build_erc_clean_sp_netlist(imn_s2p: Path, omn_s2p: Path, c_pre_pf: float, l_dchk_nh: float) -> str:
    """100% ERC 零错宽带小信号 S 参数网表（移除 aele 语句，稳定因子 K/B1/mu 由 ADS-Bridge 与精确矩阵公式直接提取！）。"""
    return f'''; Single-Stage >60% PAE PA Broadband Small-Signal S-Param & Stability (1 MHz - 12 GHz)
Options ResourceUsage=yes UseNutmegFormat=no EnableOptim=no
{_real_pa60_circuit_body(imn_s2p, omn_s2p, c_pre_pf, l_dchk_nh, save_dc_currents=False)}
Port:P1 rfin 0 Num=1 Z=50 Ohm Noise=yes
Port:P2 rfout 0 Num=2 Z=50 Ohm Noise=yes
S_Param:SP1 CalcS=yes CalcY=no CalcZ=no StatusLevel=2 SweepVar="freq" SweepPlan="SP_plan"
SweepPlan:SP_plan Start=1 MHz Stop=12 GHz Step=20 MHz
'''


def build_imn_omn_eff_check_netlist(imn_s2p: Path, omn_s2p: Path, c_pre_pf: float, l_dchk_nh: float) -> tuple[str, str]:
    """直接用 ADS 求解器实测 50Ω -> Zs_eff (含真实 C_pre + 栅偏置) 与 50Ω -> ZL_eff (含真实 L_dchk + 漏偏置)，验证解析级联精度！"""
    imn_str = str(imn_s2p.resolve()).replace("\\", "/")
    omn_str = str(omn_s2p.resolve()).replace("\\", "/")
    cpre_blk = (
        f"R:Rcpre imn_out n_cp1 R=0.15 Ohm Noise=yes\nL:Lcpre n_cp1 n_cp2 L=0.25 nH\nC:Cpre n_cp2 0 C={c_pre_pf:g} pF\n"
        if c_pre_pf > 1e-6 else ""
    )
    imn_net = f'''; Effective IMN+Cpre+GateBias S-Param Check (Port1=50Ohm, Port2=Transistor gin)
Options ResourceUsage=yes UseNutmegFormat=no EnableOptim=no
Port:P1 rfin 0 Num=1 Z=50 Ohm Noise=yes
SnP:IMN rfin imn_out 0 NumPorts=2 File="{imn_str}" Type="touchstone" InterpMode="linear" InterpDom="ri" ExtrapMode="constant"
{cpre_blk}C:Cinblk imn_out gin C=100 pF
R:Rgdmp gin n_g1 R=10 Ohm Noise=yes
L:Lgchk n_g1 v_gbyp L=22 nH
C:Cgbyp v_gbyp 0 C=22 pF
R:Rgbus v_gbyp 0 R=10 Ohm Noise=yes
Port:P2 gin 0 Num=2 Z=50 Ohm Noise=yes
S_Param:SP1 CalcS=yes CalcY=no CalcZ=no StatusLevel=1 SweepVar="freq" SweepPlan="SP_p"
SweepPlan:SP_p Start=1.5 GHz Stop=6.5 GHz Step=0.025 GHz
'''
    omn_net = f'''; Effective DrainBias+OMN S-Param Check (Port1=Transistor drain, Port2=50Ohm)
Options ResourceUsage=yes UseNutmegFormat=no EnableOptim=no
Port:P1 drain 0 Num=1 Z=50 Ohm Noise=yes
L:Ldbus 0 v_dbyp L=200 nH
R:Rdbyp v_dbyp n_db1 R=0.25 Ohm Noise=yes
L:Ldbyp n_db1 n_db2 L=0.25 nH
C:Cdbyp n_db2 0 C=22 pF
R:Rdchk drain n_dc1 R=0.35 Ohm Noise=yes
L:Ldchk n_dc1 v_dbyp L={l_dchk_nh:g} nH
C:Cdpar drain v_dbyp C=0.06 pF
C:Coutblk drain omn_in C=100 pF
SnP:OMN omn_in rfout 0 NumPorts=2 File="{omn_str}" Type="touchstone" InterpMode="linear" InterpDom="ri" ExtrapMode="constant"
Port:P2 rfout 0 Num=2 Z=50 Ohm Noise=yes
S_Param:SP1 CalcS=yes CalcY=no CalcZ=no StatusLevel=1 SweepVar="freq" SweepPlan="SP_p"
SweepPlan:SP_p Start=1.5 GHz Stop=6.5 GHz Step=0.025 GHz
'''
    return imn_net, omn_net


def build_pa60_hb_freq_netlist(imn_s2p: Path, omn_s2p: Path, c_pre_pf: float, l_dchk_nh: float, f_lo: float, f_hi: float, pavs_dbm: float) -> str:
    f_mid = 0.5 * (f_lo + f_hi)
    return f'''; Single-Stage >60% PAE Complete PA Large-Signal HB Sweep (Zero Ideal Bias-Tee)
Options ResourceUsage=yes UseNutmegFormat=no EnableOptim=no
{_real_pa60_circuit_body(imn_s2p, omn_s2p, c_pre_pf, l_dchk_nh, save_dc_currents=True)}
rf_freq = {f_mid:.3f} GHz
Pavs_dBm = {pavs_dbm:.2f}
Port:P1 n_src 0 Num=1 Z=50 Ohm P[1]=dbmtow(Pavs_dBm) Freq[1]=rf_freq Noise=yes
Short:I_In n_src rfin Mode=0 SaveCurrent=yes
Short:I_Load rfout n_load Mode=0 SaveCurrent=yes
Port:P2 n_load 0 Num=2 Z=50 Ohm
HB:HB1 MaxOrder=5 Freq[1]=rf_freq Order[1]=9 StatusLevel=2 FundOversample=2 ConvMode=1 Restart=no
Tran:HB1_tran HB_Sol=1 SteadyState=1 StatusLevel=1 Freq[1]=rf_freq Order[1]=9
Component:tahb_HB1 Module="ATAHB" Type="ModelExtractor" Tran_Analysis="HB1_tran" HB_Analysis="HB1"
ParamSweep:SweepFreq SimInstanceName[1]="HB1" StatusLevel=2 SweepVar="rf_freq" SweepPlan="FreqPlan"
SweepPlan:FreqPlan Start={f_lo:.3f} GHz Stop={f_hi:.3f} GHz Step=0.125 GHz Reverse=yes
'''


def build_pa60_power_sweep_netlist(imn_s2p: Path, omn_s2p: Path, c_pre_pf: float, l_dchk_nh: float, freq_ghz: float) -> str:
    return f'''; Single-Stage >60% PAE Power Compression Sweep (16 - 32 dBm @ {freq_ghz:.3f} GHz)
Options ResourceUsage=yes UseNutmegFormat=no EnableOptim=no
{_real_pa60_circuit_body(imn_s2p, omn_s2p, c_pre_pf, l_dchk_nh, save_dc_currents=True)}
rf_freq = {freq_ghz:.3f} GHz
Pavs_dBm = 16.0
Port:P1 n_src 0 Num=1 Z=50 Ohm P[1]=dbmtow(Pavs_dBm) Freq[1]=rf_freq Noise=yes
Short:I_In n_src rfin Mode=0 SaveCurrent=yes
Short:I_Load rfout n_load Mode=0 SaveCurrent=yes
Port:P2 n_load 0 Num=2 Z=50 Ohm
HB:HB1 MaxOrder=5 Freq[1]=rf_freq Order[1]=9 StatusLevel=1 FundOversample=2 ConvMode=1 Restart=no
ParamSweep:SweepPow SimInstanceName[1]="HB1" StatusLevel=1 SweepVar="Pavs_dBm" SweepPlan="PowPlan"
SweepPlan:PowPlan Start=16 Stop=32 Step=1
'''


def parse_all_pa60_datasets(out_dir: Path, ds_map: dict, pavs_dbm: float, f_eval_ghz: np.ndarray) -> dict:
    helper = out_dir / "_parse_pa60_ds.py"
    req = {"ds_map": ds_map, "pavs_dbm": pavs_dbm, "f_eval_ghz": f_eval_ghz.tolist()}
    (out_dir / "_parse_pa60_req.json").write_text(json.dumps(req, indent=2), encoding="utf-8")
    helper.write_text(
        f'''# -*- coding: utf-8 -*-
import json, sys
from pathlib import Path
import numpy as np
from keysight.ads import dataset
sys.path.insert(0, r"{HERE}")
from verify_complete_pa_signoff import extract_hb_sweep

out_dir = Path(r"{out_dir}")
req = json.loads((out_dir / "_parse_pa60_req.json").read_text(encoding="utf-8"))
ds_map = req["ds_map"]
pavs = float(req["pavs_dbm"])
f_eval = np.asarray(req["f_eval_ghz"], dtype=np.float64) * 1e9

res = {{}}
for key in ("l1_surrem_realbias", "l3_realem_realbias"):
    with dataset.open(ds_map[key]) as ds:
        hb = extract_hb_sweep(ds, "rf_freq", fixed_pavs=pavs)
    res[key] = {{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in hb.items()}}

with dataset.open(ds_map["l3_powsweep"]) as ds:
    pw = extract_hb_sweep(ds, "Pavs_dBm", fixed_pavs=None)
    lin_g = float(pw["Gain_T_dB"][0])
    comp = lin_g - pw["Gain_T_dB"]
    p1 = float(np.interp(1.0, comp, pw["Pout_dBm"])) if np.max(comp) >= 1.0 else None
    p3 = float(np.interp(3.0, comp, pw["Pout_dBm"])) if np.max(comp) >= 3.0 else None
    res["l3_powsweep"] = {{
        "pavs": pw["x"].tolist(),
        "pout": pw["Pout_dBm"].tolist(),
        "pae_avs": pw["PAE_avs_pct"].tolist(),
        "gain_t": pw["Gain_T_dB"].tolist(),
        "lin_gain_dB": lin_g,
        "P1dB_dBm": p1,
        "P3dB_dBm": p3,
    }}

# 精确从 S 矩阵直接计算 1MHz-12GHz 宽带 Rollett K, B1, Edwards-Sinsky mu (无需 aele，ERC 0 error!)
with dataset.open(ds_map["l3_sp"]) as ds:
    bl = next(b for b in ds.values() if "S[1,1]" in b.to_dataframe().columns)
    df = bl.to_dataframe()
    f = np.asarray(df.index, dtype=np.float64)
    s11 = df["S[1,1]"].to_numpy(dtype=np.complex128)
    s12 = df["S[1,2]"].to_numpy(dtype=np.complex128)
    s21 = df["S[2,1]"].to_numpy(dtype=np.complex128)
    s22 = df["S[2,2]"].to_numpy(dtype=np.complex128)
    delta = s11 * s22 - s12 * s21
    num_k = 1.0 - np.abs(s11)**2 - np.abs(s22)**2 + np.abs(delta)**2
    den_k = np.maximum(2.0 * np.abs(s12 * s21), 1e-12)
    k_arr = num_k / den_k
    b1_arr = 1.0 + np.abs(s11)**2 - np.abs(s22)**2 - np.abs(delta)**2
    mu_arr = (1.0 - np.abs(s11)**2) / np.maximum(np.abs(s22 - np.conj(s11) * delta) + np.abs(s12 * s21), 1e-12)
    m_b = (f >= f_eval[0] - 1e6) & (f <= f_eval[-1] + 1e6)
    m_em = f >= 500e6 - 1e3
    i_mu_all = int(np.nanargmin(mu_arr))
    i_mu_em = int(np.where(m_em)[0][np.nanargmin(mu_arr[m_em])])
    s11_db = 20.0 * np.log10(np.maximum(np.abs(s11), 1e-6))
    s21_db = 20.0 * np.log10(np.maximum(np.abs(s21), 1e-6))
    res["l3_sp"] = {{
        "min_K": float(np.nanmin(k_arr)),
        "min_B1": float(np.nanmin(b1_arr)),
        "min_mu": float(np.nanmin(mu_arr)),
        "min_mu_freq_mhz": round(float(f[i_mu_all] / 1e6), 1),
        "uncond_stable": bool(np.nanmin(k_arr) > 1.0 and np.nanmin(b1_arr) > 0.0 and np.nanmin(mu_arr) > 1.0),
        "min_K_ge500mhz": float(np.nanmin(k_arr[m_em])),
        "min_B1_ge500mhz": float(np.nanmin(b1_arr[m_em])),
        "min_mu_ge500mhz": float(np.nanmin(mu_arr[m_em])),
        "min_mu_ge500mhz_freq_mhz": round(float(f[i_mu_em] / 1e6), 1),
        "uncond_stable_ge500mhz": bool(np.nanmin(k_arr[m_em]) > 1.0 and np.nanmin(b1_arr[m_em]) > 0.0 and np.nanmin(mu_arr[m_em]) > 1.0),
        "band_max_S11_dB": float(np.max(s11_db[m_b])),
        "band_min_S11_dB": float(np.min(s11_db[m_b])),
        "band_min_S21_dB": float(np.min(s21_db[m_b])),
        "band_max_S21_dB": float(np.max(s21_db[m_b])),
        "s11_eval_db": np.interp(f_eval, f, s11_db).tolist(),
        "s21_eval_db": np.interp(f_eval, f, s21_db).tolist(),
    }}

# 实测 IMN+Cpre+GateBias 与 DrainBias+OMN 呈现给晶体管的精确复反射系数 Gs_eff(f), GL_eff(f)
for key, col in (("imn_eff", "S[2,2]"), ("omn_eff", "S[1,1]")):
    with dataset.open(ds_map[key]) as ds:
        bl = next(b for b in ds.values() if col in b.to_dataframe().columns)
        df = bl.to_dataframe()
        f = np.asarray(df.index, dtype=np.float64)
        sv = df[col].to_numpy(dtype=np.complex128)
        g_re = np.interp(f_eval, f, sv.real)
        g_im = np.interp(f_eval, f, sv.imag)
        res[key] = {{"re": g_re.tolist(), "im": g_im.tolist()}}

(out_dir / "_parsed_pa60.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print("PARSE_PA60_OK")
''',
        encoding="utf-8",
    )
    proc = subprocess.run([str(ADS_PYTHON), "-B", str(helper)], capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"解析数据集失败:\n{proc.stdout}\n{proc.stderr}")
    return json.loads((out_dir / "_parsed_pa60.json").read_text(encoding="utf-8"))


def draw_smith_grid(ax):
    th = np.linspace(0, 2 * np.pi, 300)
    ax.plot(np.cos(th), np.sin(th), "k-", lw=1.1)
    ax.axhline(0, color="#64748b", lw=0.6)
    for r in (0.2, 0.5, 1.0, 2.0):
        cx = r / (1.0 + r)
        rad = 1.0 / (1.0 + r)
        ax.plot(cx + rad * np.cos(th), rad * np.sin(th), color="#cbd5e1", lw=0.6)
    for x in (0.5, 1.0, 2.0, -0.5, -1.0, -2.0):
        rad = 1.0 / abs(x)
        cy = 1.0 / x
        xs = 1.0 + rad * np.cos(th)
        ys = cy + rad * np.sin(th)
        inside = xs**2 + ys**2 <= 1.001
        ax.plot(np.where(inside, xs, np.nan), np.where(inside, ys, np.nan), color="#e2e8f0", lw=0.55)
    ax.set_aspect("equal")
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--f-lo", type=float, default=2.000)
    parser.add_argument("--f-hi", type=float, default=2.625)
    parser.add_argument("--ga-gens", type=int, default=110)
    parser.add_argument("--seed", type=int, default=202660)
    parser.add_argument("--out-dir", type=Path, default=HERE / "pa60_pulled_match")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    f_eval_ghz = np.round(np.arange(args.f_lo, args.f_hi + 1e-6, 0.125), 3)
    targets = extract_pulled_targets(f_eval_ghz, out_dir)

    # 加载物理损耗校准 EM 集成（若存在 LossCalib 权重则优先使用）+ 3 模型完整二端口有源 PA 代理
    if (HERE / "surrogate_ensemble_v5_losscalib.pt").exists() and (HERE / "surrogate_ensemble_v3_losscalib.pt").exists():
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
        ms, fhz = load_em_family(ck, device)
        em_families.append((name, ms))
        sim_freqs_hz = fhz

    pa_ckpt = torch.load(HERE / "full_pa" / "full_pa_active_surrogate.pt", map_location="cpu", weights_only=True)
    pa_models = []
    for sd in pa_ckpt["models_state_dict"]:
        m = FullPAActiveSurrogate(in_dim=int(pa_ckpt["in_dim"]), hidden=int(pa_ckpt["hidden"]), n_blocks=int(pa_ckpt["n_blocks"])).to(device)
        m.load_state_dict(sd)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        pa_models.append(m)

    # Stage 1: 3 岛协同 GA 联合优化 (IMN_mask, C_pre_E12, OMN_mask, L_dchk_E12, Pavs)
    t0 = time.time()
    fast_fams = [f for f in em_families if f[0] in ("v5_losscalib", "v3_losscalib", "v5_toporing", "v3_r3")] or em_families[:2]
    fast_ev = PulledPA60Evaluator(fast_fams, pa_models, sim_freqs_hz, targets, use_tta=True)
    pop_size = 180
    archive = {}
    for island in range(3):
        rng = np.random.default_rng(args.seed + 1301 * (island + 1))
        pop_imn = np.stack([random_valid_mask(8, rng) for _ in range(pop_size)], axis=0)
        pop_omn = np.stack([random_valid_mask(8, rng) for _ in range(pop_size)], axis=0)
        pop_cp = rng.integers(0, len(E12_CPRE_PF), size=pop_size)
        pop_ld = rng.integers(0, len(E12_LDCHK_NH), size=pop_size)
        pop_pav = rng.uniform(26.5, 29.8, size=pop_size)

        for gen in range(1, args.ga_gens + 1):
            fit, det = fast_ev.evaluate_batch(pop_imn, pop_omn, pop_cp, pop_ld, pop_pav, member_wise_risk=True)
            order = np.argsort(fit)
            for idx in order[:20]:
                # 修复左右翻转端口交换 Bug：仅允许上下镜像去重，保留 Port1/Port2 非对称朝向！
                key = (canonical_vflip_key(pop_imn[idx]) + canonical_vflip_key(pop_omn[idx])).hex() + f"_{pop_cp[idx]}_{pop_ld[idx]}"
                if key not in archive or float(fit[idx]) < archive[key]["fast_fitness"]:
                    archive[key] = {
                        "imn": pop_imn[idx].copy(),
                        "omn": pop_omn[idx].copy(),
                        "cp_idx": int(pop_cp[idx]),
                        "ld_idx": int(pop_ld[idx]),
                        "pavs": float(pop_pav[idx]),
                        "fast_fitness": float(fit[idx]),
                    }
            if gen == 1 or gen % 55 == 0 or gen == args.ga_gens:
                b = order[0]
                print(
                    f"  [Island {island} Gen {gen:03d}/{args.ga_gens}] fit={fit[b]:.2f} | "
                    f"PAE_avs={det['min_PAE_avs'][b]:.1f}~{det['avg_PAE_avs'][b]:.1f}% (std={det['pae_e2e_std'][b]:.2f}%) | "
                    f"S11<={det['max_S11_dB'][b]:.1f}dB | dGs={det['mean_gs_err'][b]:.3f} dGL={det['mean_gl_err'][b]:.3f} | "
                    f"Pout>={det['min_Pout'][b]:.2f} | Cpre={E12_CPRE_PF[pop_cp[b]]}pF Ld={E12_LDCHK_NH[pop_ld[b]]}nH Pavs={pop_pav[b]:.1f}",
                    flush=True,
                )

            next_imn = [pop_imn[i].copy() for i in order[:8]]
            next_omn = [pop_omn[i].copy() for i in order[:8]]
            next_cp = [int(pop_cp[i]) for i in order[:8]]
            next_ld = [int(pop_ld[i]) for i in order[:8]]
            next_pav = [float(pop_pav[i]) for i in order[:8]]
            n_inj = int(pop_size * (0.18 * (1.0 - 0.65 * gen / args.ga_gens)))
            for _ in range(n_inj):
                next_imn.append(random_valid_mask(8, rng))
                next_omn.append(random_valid_mask(8, rng))
                next_cp.append(int(rng.integers(0, len(E12_CPRE_PF))))
                next_ld.append(int(rng.integers(0, len(E12_LDCHK_NH))))
                next_pav.append(float(rng.uniform(26.5, 29.8)))
            mut_rate = 0.085 - 0.05 * (gen / args.ga_gens)
            while len(next_imn) < pop_size:
                t1 = rng.integers(0, pop_size, size=4)
                t2 = rng.integers(0, pop_size, size=4)
                i1, i2 = t1[np.argmin(fit[t1])], t2[np.argmin(fit[t2])]
                c_imn = crossover_and_mutate(pop_imn[i1], pop_imn[i2], rng, mut_rate)
                c_omn = crossover_and_mutate(pop_omn[i1], pop_omn[i2], rng, mut_rate)
                if c_imn is not None and c_omn is not None:
                    next_imn.append(c_imn)
                    next_omn.append(c_omn)
                    cp_c = int(pop_cp[i1] if rng.random() < 0.5 else pop_cp[i2])
                    if rng.random() < 0.25:
                        cp_c = int(np.clip(cp_c + rng.integers(-2, 3), 0, len(E12_CPRE_PF) - 1))
                    ld_c = int(pop_ld[i1] if rng.random() < 0.5 else pop_ld[i2])
                    if rng.random() < 0.20:
                        ld_c = int(rng.integers(0, len(E12_LDCHK_NH)))
                    next_cp.append(cp_c)
                    next_ld.append(ld_c)
                    p_new = 0.5 * (pop_pav[i1] + pop_pav[i2]) + float(rng.normal(0.0, 0.28))
                    next_pav.append(float(np.clip(p_new, 26.5, 29.8)))
            pop_imn = np.stack(next_imn[:pop_size], axis=0)
            pop_omn = np.stack(next_omn[:pop_size], axis=0)
            pop_cp = np.array(next_cp[:pop_size], dtype=np.int64)
            pop_ld = np.array(next_ld[:pop_size], dtype=np.int64)
            pop_pav = np.array(next_pav[:pop_size], dtype=np.float64)

    # Stage 2: 完整集成 + 严格可行解优先选优 (Feasibility-First) + E12 穷举精修 (C_pre, L_dchk)
    pa60_spec = {"pout_min_dbm": 40.5, "s11_max_db": -10.0, "gain_t_min_db": 11.5, "harm_2f0_min_mag": 0.85}
    cands = sorted(archive.values(), key=lambda x: x["fast_fitness"])[:200]
    imn_b = np.stack([c["imn"] for c in cands], axis=0)
    omn_b = np.stack([c["omn"] for c in cands], axis=0)
    cp_b = np.array([c["cp_idx"] for c in cands], dtype=np.int64)
    ld_b = np.array([c["ld_idx"] for c in cands], dtype=np.int64)
    pav_b = np.array([round(c["pavs"], 1) for c in cands], dtype=np.float64)

    full_ev = PulledPA60Evaluator(em_families, pa_models, sim_freqs_hz, targets, use_tta=True)
    lcb_all, pout_all, s11_all, gt_all, h2_all, pmin_all = [], [], [], [], [], []
    for s in range(0, len(cands), 40):
        _, d_sub = full_ev.evaluate_batch(imn_b[s:s+40], omn_b[s:s+40], cp_b[s:s+40], ld_b[s:s+40], pav_b[s:s+40], member_wise_risk=True)
        lcb_all.append(d_sub["lcb_pae_score"])
        pout_all.append(d_sub["pout_curve"])
        s11_all.append(d_sub["s11_db_curve"])
        gt_all.append(d_sub["gt_curve"])
        h2_all.append(d_sub["harm_2f0_min"])
        pmin_all.append(d_sub["min_PAE_avs"])
    best_i, _ = select_feasible_first(
        np.concatenate(lcb_all, axis=0),
        np.concatenate(pout_all, axis=0),
        np.concatenate(s11_all, axis=0),
        np.concatenate(gt_all, axis=0),
        np.concatenate(h2_all, axis=0),
        pa60_spec,
        min_pae_req=60.0,
        pae_min_arr=np.concatenate(pmin_all, axis=0),
    )

    # 对最优拓扑穷举全部 13×5 = 65 组标准 E12 (C_pre, L_dchk) 组合精修（同样严格可行解优先！）
    win_imn = imn_b[best_i : best_i + 1]
    win_omn = omn_b[best_i : best_i + 1]
    win_pav = float(pav_b[best_i])
    grid_cp, grid_ld = np.meshgrid(np.arange(len(E12_CPRE_PF)), np.arange(len(E12_LDCHK_NH)), indexing="ij")
    gcp, gld = grid_cp.ravel(), grid_ld.ravel()
    gpav = np.full(len(gcp), win_pav, dtype=np.float64)
    _, d_pol = full_ev.evaluate_batch(
        np.repeat(win_imn, len(gcp), axis=0),
        np.repeat(win_omn, len(gcp), axis=0),
        gcp, gld, gpav, member_wise_risk=True,
    )
    pol_i, feas_diag = select_feasible_first(
        d_pol["lcb_pae_score"],
        d_pol["pout_curve"],
        d_pol["s11_db_curve"],
        d_pol["gt_curve"],
        d_pol["harm_2f0_min"],
        pa60_spec,
        min_pae_req=60.0,
        pae_min_arr=d_pol["min_PAE_avs"],
    )
    print(f"[PA60 Feasibility-First] {json.dumps(feas_diag, ensure_ascii=False)}", flush=True)
    best_cp_idx = int(gcp[pol_i])
    best_ld_idx = int(gld[pol_i])
    c_pre_pf = float(E12_CPRE_PF[best_cp_idx])
    l_dchk_nh = float(E12_LDCHK_NH[best_ld_idx])

    _, best_det = full_ev.evaluate_batch(
        win_imn, win_omn, np.array([best_cp_idx]), np.array([best_ld_idx]), np.array([win_pav]),
        member_wise_risk=True, return_full_s=True,
    )
    design_elapsed = time.time() - t0

    np.save(out_dir / "best_imn_mask.npy", win_imn[0].astype(np.uint8), allow_pickle=False)
    np.save(out_dir / "best_omn_mask.npy", win_omn[0].astype(np.uint8), allow_pickle=False)
    pred_imn_s2p = out_dir / "pred_IMN.s2p"
    pred_omn_s2p = out_dir / "pred_OMN.s2p"
    write_touchstone_s2p(pred_imn_s2p, sim_freqs_hz, best_det["s_imn_full"][0], comment="v5 15-model predicted IMN")
    write_touchstone_s2p(pred_omn_s2p, sim_freqs_hz, best_det["s_omn_full"][0], comment="v5 15-model predicted OMN")

    print(
        f"\n[PA60 Surrogate Winner ({design_elapsed:.1f}s)] C_pre={c_pre_pf} pF | L_dchk={l_dchk_nh} nH | Pavs={win_pav:.1f} dBm\n"
        f"  预测 PAE_avs = {best_det['min_PAE_avs'][0]:.2f}% ~ {best_det['pae_avs_curve'][0].max():.2f}% (avg {best_det['avg_PAE_avs'][0]:.2f}%, std={best_det['pae_e2e_std'][0]:.2f}%)\n"
        f"  预测 PAE_PA  = {best_det['min_PAE_PA'][0]:.2f}% ~ {best_det['pae_pa_curve'][0].max():.2f}% | Pout >= {best_det['min_Pout'][0]:.2f} dBm | Gain_T >= {best_det['min_Gain_T'][0]:.2f} dB\n"
        f"  预测 |S11_LS| <= {best_det['max_S11_dB'][0]:.2f} dB | |Gs - Gs_opt|={best_det['mean_gs_err'][0]:.3f} | |GL - GL_opt|={best_det['mean_gl_err'][0]:.3f}",
        flush=True,
    )

    # Stage 3: 通过 ADS-Bridge 2.3.5 在真实 ADS 2026 中建工作区、版图、GDS、Momentum EM 及 100% ERC 零错真值电路签核！
    def _force_rm(func, path_str, _exc):
        os.chmod(path_str, stat.S_IWRITE)
        func(path_str)

    ws_path = out_dir / "pa60_pulled_match_wrk"
    if ws_path.exists():
        shutil.rmtree(ws_path, onexc=_force_rm)
    wf = bridge.headless_workflow(
        ws_path,
        [
            {"op": "library.create", "args": {"name": "PA60_PulledMatch_lib", "layout_technology": True}},
            {"op": "layout.build", "args": {"design": "PA60_PulledMatch_lib:IMN_pixel:layout", "shapes": mask_to_bridge_layout_shapes(win_imn[0])}},
            {"op": "layout.export_gds", "args": {"design": "PA60_PulledMatch_lib:IMN_pixel:layout"}},
            {"op": "layout.build", "args": {"design": "PA60_PulledMatch_lib:OMN_pixel:layout", "shapes": mask_to_bridge_layout_shapes(win_omn[0])}},
            {"op": "layout.export_gds", "args": {"design": "PA60_PulledMatch_lib:OMN_pixel:layout"}},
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
    real_imn_dc_s2p = out_dir / "real_IMN_dc.s2p"
    real_omn_dc_s2p = out_dir / "real_OMN_dc.s2p"
    write_dc_anchored_s2p_from_file(real_imn_s2p, real_imn_dc_s2p, comment="DC-anchored PA60 Real IMN")
    write_dc_anchored_s2p_from_file(real_omn_s2p, real_omn_dc_s2p, comment="DC-anchored PA60 Real OMN")

    net_dir = out_dir / "bridge_netlists"
    net_dir.mkdir(exist_ok=True)
    ws_data_dir = ws_path / "data"
    ws_data_dir.mkdir(exist_ok=True)
    f_mid = 0.5 * (args.f_lo + args.f_hi)
    imn_eff_net, omn_eff_net = build_imn_omn_eff_check_netlist(real_imn_s2p, real_omn_s2p, c_pre_pf, l_dchk_nh)

    netlists = {
        "imn_eff": imn_eff_net,
        "omn_eff": omn_eff_net,
        "l1_surrem_realbias": build_pa60_hb_freq_netlist(pred_imn_s2p, pred_omn_s2p, c_pre_pf, l_dchk_nh, args.f_lo, args.f_hi, win_pav),
        "l3_realem_realbias": build_pa60_hb_freq_netlist(real_imn_s2p, real_omn_s2p, c_pre_pf, l_dchk_nh, args.f_lo, args.f_hi, win_pav),
        "l3_sp": build_erc_clean_sp_netlist(real_imn_dc_s2p, real_omn_dc_s2p, c_pre_pf, l_dchk_nh),
        "l3_powsweep": build_pa60_power_sweep_netlist(real_imn_s2p, real_omn_s2p, c_pre_pf, l_dchk_nh, f_mid),
    }

    erc_summary = {}
    ds_map = {}
    job_ids = {}
    for key, text in netlists.items():
        ckt = net_dir / f"{key}.ckt"
        ckt.write_text(text, encoding="utf-8")
        erc = bridge.netlist_check(ckt, mode="tb")
        erc_summary[key] = {"ok": erc["ok"], "errors": erc["error_count"], "warnings": erc["warning_count"]}
        print(f"  [ADS-Bridge ERC] {key}: ok={erc['ok']} (err={erc['error_count']}, warn={erc['warning_count']})", flush=True)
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
            raise RuntimeError(f"ADS-Bridge 仿真 {key} 失败: {job}")
        ds_map[key] = job["dataset"]
        job_ids[key] = job["job_id"]
        print(f"  [ADS-Bridge SIM] {key}: SUCCEEDED ({job['job_id'][:10]}...)", flush=True)

    sp_comp = bridge.dataset_compress(
        bridge.STANDALONE_SESSION,
        job_ids["l3_sp"],
        block="SP1.SP",
        axis="freq",
        band_hz=[args.f_lo * 1e9, args.f_hi * 1e9],
    )
    bridge.dds_build(
        ws_path,
        dataset_name="l3_sp",
        output_dds=ws_path / "pa60_signoff.dds",
        pages=[
            {
                "name": "PA60_PulledMatch_Signoff",
                "plots": [
                    {"kind": "rect", "title": "Input Return Loss dB(S(1,1))", "traces": ["dB(S(1,1))"]},
                    {"kind": "rect", "title": "Small-Signal Gain dB(S(2,1))", "traces": ["dB(S(2,1))"]},
                    {"kind": "smith", "title": "Input S(1,1) Smith", "traces": ["S(1,1)"]},
                    {"kind": "smith", "title": "Output S(2,2) Smith", "traces": ["S(2,2)"]},
                ],
                "cols": 2,
            }
        ],
    )

    parsed = parse_all_pa60_datasets(out_dir, ds_map, win_pav, f_eval_ghz)
    real_s = np.load(out_dir / "real_momentum_s.npz")
    freq_em_ghz = real_s["freq_hz"] / 1e9
    m_f1 = (freq_em_ghz >= args.f_lo - 0.02) & (freq_em_ghz <= args.f_hi + 0.02)
    m_f2 = (freq_em_ghz >= 2.0 * args.f_lo - 0.05) & (freq_em_ghz <= 2.0 * args.f_hi + 0.05)

    p_pae_avs = best_det["pae_avs_curve"][0]
    p_pae_pa = best_det["pae_pa_curve"][0]
    p_de = best_det["de_curve"][0]
    p_pout = best_det["pout_curve"][0]
    p_gt = best_det["gt_curve"][0]
    p_s11 = best_det["s11_db_curve"][0]
    p_gs = best_det["gs1_c"][0]
    p_gl = best_det["gl1_c"][0]

    l1 = parsed["l1_surrem_realbias"]
    l3 = parsed["l3_realem_realbias"]
    sp_sum = parsed["l3_sp"]
    pw_sum = parsed["l3_powsweep"]

    l1_pae_avs = np.asarray(l1["PAE_avs_pct"])
    l3_pae_avs = np.asarray(l3["PAE_avs_pct"])
    l3_pae_pa = np.asarray(l3["PAE_pct"])
    l3_de = np.asarray(l3["DE_pct"])
    l3_pout = np.asarray(l3["Pout_dBm"])
    l3_gt = np.asarray(l3["Gain_T_dB"])
    l3_s11 = np.asarray(l3["S11_LS_dB"])
    l3_hd2 = np.asarray(l3["HD2_dBc"])
    real_gs = np.asarray(parsed["imn_eff"]["re"]) + 1j * np.asarray(parsed["imn_eff"]["im"])
    real_gl = np.asarray(parsed["omn_eff"]["re"]) + 1j * np.asarray(parsed["omn_eff"]["im"])

    def mae(a, b):
        return round(float(np.mean(np.abs(a - b))), 3)

    report = {
        "band_ghz": [args.f_lo, args.f_hi],
        "feasibility_selection": feas_diag,
        "design_time_sec": round(design_elapsed, 2),
        "bom": {
            "C_pre_pF": c_pre_pf,
            "L_dchk_nH": l_dchk_nh,
            "L_gchk_nH": 22.0,
            "C_inblk_pF": 100.0,
            "C_outblk_pF": 100.0,
            "Pavs_dBm": win_pav,
        },
        "erc_all_pass": all(v["ok"] for v in erc_summary.values()),
        "erc_summary": erc_summary,
        "workspace_path": str(ws_path),
        "dds_path": str(ws_path / "pa60_signoff.dds"),
        "gds": {"IMN": str(out_dir / "IMN_pixel.gds"), "OMN": str(out_dir / "OMN_pixel.gds")},
        "job_ids": job_ids,
        "sp_bridge_compress": sp_comp.get("network_properties", {}),
        "em_gap": {
            "imn_fund_vec_mae": round(complex_vec_mae(best_det["s_imn_full"][0, m_f1], real_s["s_imn"][m_f1]), 4),
            "omn_fund_vec_mae": round(complex_vec_mae(best_det["s_omn_full"][0, m_f1], real_s["s_omn"][m_f1]), 4),
            "imn_2f0_vec_mae": round(complex_vec_mae(best_det["s_imn_full"][0, m_f2], real_s["s_imn"][m_f2]), 4),
            "omn_2f0_vec_mae": round(complex_vec_mae(best_det["s_omn_full"][0, m_f2], real_s["s_omn"][m_f2]), 4),
        },
        "pulled_impedance_match": {
            "pred_mean_abs_Gs_minus_Gsopt": round(float(np.mean(np.abs(p_gs - targets["gs_opt"]))), 4),
            "real_mean_abs_Gs_minus_Gsopt": round(float(np.mean(np.abs(real_gs - targets["gs_opt"]))), 4),
            "pred_mean_abs_GL_minus_GLopt": round(float(np.mean(np.abs(p_gl - targets["gl_opt"]))), 4),
            "real_mean_abs_GL_minus_GLopt": round(float(np.mean(np.abs(real_gl - targets["gl_opt"]))), 4),
            "Gs_pred_vs_real_vec_mae": round(float(np.mean(np.abs(p_gs - real_gs))), 4),
            "GL_pred_vs_real_vec_mae": round(float(np.mean(np.abs(p_gl - real_gl))), 4),
        },
        "model_vs_ads_L3_gap": {
            "L1_active_plus_realbias_PAE_avs_MAE": mae(p_pae_avs, l1_pae_avs),
            "L3_end2end_PAE_avs_MAE": mae(p_pae_avs, l3_pae_avs),
            "L3_end2end_PAE_PA_MAE": mae(p_pae_pa, l3_pae_pa),
            "L3_end2end_DE_MAE": mae(p_de, l3_de),
            "L3_end2end_Pout_MAE_dB": mae(p_pout, l3_pout),
            "L3_end2end_GainT_MAE_dB": mae(p_gt, l3_gt),
            "L3_end2end_S11_LS_MAE_dB": mae(p_s11, l3_s11),
        },
        "pred_summary": {
            "PAE_avs_min_max_avg": [round(float(p_pae_avs.min()), 2), round(float(p_pae_avs.max()), 2), round(float(p_pae_avs.mean()), 2)],
            "PAE_PA_min_max_avg": [round(float(p_pae_pa.min()), 2), round(float(p_pae_pa.max()), 2), round(float(p_pae_pa.mean()), 2)],
            "Pout_min_max": [round(float(p_pout.min()), 2), round(float(p_pout.max()), 2)],
            "GainT_min_max": [round(float(p_gt.min()), 2), round(float(p_gt.max()), 2)],
            "S11_LS_max_dB": round(float(p_s11.max()), 2),
        },
        "ads_L3_real_pcb_summary": {
            "all_points_PAE_avs_over_60": bool(np.all(l3_pae_avs > 60.0)),
            "all_points_PAE_PA_over_60": bool(np.all(l3_pae_pa > 60.0)),
            "PAE_avs_min_max_avg": [round(float(l3_pae_avs.min()), 2), round(float(l3_pae_avs.max()), 2), round(float(l3_pae_avs.mean()), 2)],
            "PAE_PA_min_max_avg": [round(float(l3_pae_pa.min()), 2), round(float(l3_pae_pa.max()), 2), round(float(l3_pae_pa.mean()), 2)],
            "DE_min_max_avg": [round(float(l3_de.min()), 2), round(float(l3_de.max()), 2), round(float(l3_de.mean()), 2)],
            "Pout_min_max": [round(float(l3_pout.min()), 2), round(float(l3_pout.max()), 2)],
            "GainT_min_max": [round(float(l3_gt.min()), 2), round(float(l3_gt.max()), 2)],
            "S11_LS_min_max_dB": [round(float(l3_s11.min()), 2), round(float(l3_s11.max()), 2)],
            "S11_SS_min_max_dB": [round(sp_sum["band_min_S11_dB"], 2), round(sp_sum["band_max_S11_dB"], 2)],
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
            "P3dB_fmid_dBm": round(pw_sum["P3dB_dBm"], 2) if pw_sum["P3dB_dBm"] is not None else None,
        },
        "per_freq": [
            {
                "freq_ghz": float(f_eval_ghz[i]),
                "Zs_opt": f"{targets['zs_opt'][i].real:.2f}{targets['zs_opt'][i].imag:+.2f}j",
                "Zs_real": f"{gamma_to_z(real_gs[i]).real:.2f}{gamma_to_z(real_gs[i]).imag:+.2f}j",
                "ZL_opt": f"{targets['zl_opt'][i].real:.2f}{targets['zl_opt'][i].imag:+.2f}j",
                "ZL_real": f"{gamma_to_z(real_gl[i]).real:.2f}{gamma_to_z(real_gl[i]).imag:+.2f}j",
                "Pred_PAE_avs": round(float(p_pae_avs[i]), 2),
                "ADS_PAE_avs": round(float(l3_pae_avs[i]), 2),
                "ADS_PAE_PA": round(float(l3_pae_pa[i]), 2),
                "ADS_DE": round(float(l3_de[i]), 2),
                "Pred_Pout": round(float(p_pout[i]), 2),
                "ADS_Pout": round(float(l3_pout[i]), 2),
                "Pred_S11": round(float(p_s11[i]), 2),
                "ADS_S11": round(float(l3_s11[i]), 2),
                "ADS_HD2": round(float(l3_hd2[i]), 2),
            }
            for i in range(len(f_eval_ghz))
        ],
    }
    (out_dir / "pa60_signoff_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 6 宫格总报告图（含 Smith 圆图牵引阻抗匹配对比！）
    fig = plt.figure(figsize=(16.5, 9.6), dpi=150)
    gs = fig.add_gridspec(2, 3, hspace=0.34, wspace=0.28)

    gs_lay = gs[0, 0].subgridspec(1, 2, wspace=0.18)
    draw_pixel_layout(fig.add_subplot(gs_lay[0, 0]), win_imn[0], title=f"IMN ({win_imn[0].mean()*100:.0f}% Cu)\n+ Cpre={c_pre_pf:g}pF")
    draw_pixel_layout(fig.add_subplot(gs_lay[0, 1]), win_omn[0], title=f"OMN ({win_omn[0].mean()*100:.0f}% Cu)\n+ Ld={l_dchk_nh:g}nH")

    # (2) 双轨迹 Smith 圆图：50Ω -> Zs_opt (IMN) 与 50Ω -> ZL_opt (OMN)
    ax = fig.add_subplot(gs[0, 1])
    draw_smith_grid(ax)
    ax.plot(targets["gs_opt"].real, targets["gs_opt"].imag, "r*", ms=8.5, label="Pulled Zs_opt Target")
    ax.plot(p_gs.real, p_gs.imag, "r--o", lw=1.3, ms=3.5, label="IMN Pred Gs_eff")
    ax.plot(real_gs.real, real_gs.imag, "r-D", lw=1.7, ms=4.2, label="IMN ADS Real Gs_eff")
    ax.plot(targets["gl_opt"].real, targets["gl_opt"].imag, "b*", ms=8.5, label="Pulled ZL_opt Target")
    ax.plot(p_gl.real, p_gl.imag, "b--o", lw=1.3, ms=3.5, label="OMN Pred GL_eff")
    ax.plot(real_gl.real, real_gl.imag, "b-s", lw=1.7, ms=4.2, label="OMN ADS Real GL_eff")
    ax.set_title("Smith Chart: 50 Ohm -> Pulled Zs_opt & ZL_opt")
    ax.legend(fontsize=6.5, loc="lower right", ncol=1)

    # (3) 单级 PA 效率 (>60% 红线!)
    ax = fig.add_subplot(gs[0, 2])
    ax.fill_between(f_eval_ghz, p_pae_avs - best_det["pae_avs_std_curve"][0], p_pae_avs + best_det["pae_avs_std_curve"][0], color="#2563eb", alpha=0.14)
    ax.plot(f_eval_ghz, targets["ceil_pae"], "k:*", lw=1.4, ms=6, label="Pulled Ceiling PAE_avs")
    ax.plot(f_eval_ghz, p_pae_avs, "b--o", lw=1.8, ms=5, label=f"Model Pred PAE_avs (avg {p_pae_avs.mean():.1f}%)")
    ax.plot(f_eval_ghz, l3_pae_avs, "r-D", lw=2.1, ms=5.5, label=f"ADS Real PAE_avs (min {l3_pae_avs.min():.1f}%, MAE {report['model_vs_ads_L3_gap']['L3_end2end_PAE_avs_MAE']:.2f}%)")
    ax.plot(f_eval_ghz, l3_pae_pa, "g-^", lw=1.6, ms=4.5, label=f"ADS Real PAE_PA (min {l3_pae_pa.min():.1f}%)")
    ax.axhline(60.0, color="#dc2626", ls="--", lw=1.4, label="> 60% Efficiency Spec")
    ax.set_title(f"Single-Stage PA Efficiency (%) | Pavs={win_pav:.1f} dBm")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Efficiency (%)")
    ax.set_ylim(52, 80)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=6.8, loc="lower left")

    # (4) 输出功率 & 换能增益
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(f_eval_ghz, p_pout, "b--o", lw=1.8, ms=5, label="Pout Model Pred")
    ax.plot(f_eval_ghz, l3_pout, "r-D", lw=2.0, ms=5, label=f"Pout ADS Real (MAE {report['model_vs_ads_L3_gap']['L3_end2end_Pout_MAE_dB']:.2f} dB)")
    ax.set_ylabel("Pout (dBm)", color="#dc2626")
    ax.set_ylim(39.5, 42.8)
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(f_eval_ghz, p_gt, "c--^", lw=1.4, ms=4, label="Gain_T Pred")
    ax2.plot(f_eval_ghz, l3_gt, "g-s", lw=1.6, ms=4.5, label="Gain_T ADS Real")
    ax2.set_ylabel("Gain_T (dB)", color="#15803d")
    ax2.set_ylim(10.0, 15.5)
    ax.set_title("Output Power & Transducer Gain")
    ax.set_xlabel("Frequency (GHz)")
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, fontsize=6.9, loc="lower left")

    # (5) 输入回损 |S11| (50 Ohm -> Zs_opt) + 宽带稳定性
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(f_eval_ghz, p_s11, "b--o", lw=1.8, ms=5, label="LS |S11| Model Pred")
    ax.plot(f_eval_ghz, l3_s11, "r-D", lw=2.0, ms=5, label=f"LS |S11| ADS Real (MAE {report['model_vs_ads_L3_gap']['L3_end2end_S11_LS_MAE_dB']:.2f} dB)")
    ax.plot(f_eval_ghz, sp_sum["s11_eval_db"], "m-^", lw=1.4, ms=4.5, label="SS |S11| ADS Real")
    ax.axhline(-10.0, color="k", ls=":", lw=1.4, label="-10 dB Match Spec")
    ax.set_title(f"50 Ohm Input Match |S11| | 1M-12G K>={sp_sum['min_K']:.2f}, mu>={sp_sum['min_mu']:.2f}")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("|S11| (dB)")
    ax.set_ylim(-28, 0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.0, loc="lower left")

    # (6) 中心频点功率压缩曲线 (P1dB / P3dB & Peak PAE)
    ax = fig.add_subplot(gs[1, 2])
    pv_x = np.asarray(pw_sum["pavs"])
    ax.plot(pv_x, pw_sum["pout"], "r-o", lw=1.9, ms=4, label=f"Pout (P1dB={pw_sum['P1dB_dBm']:.1f}, P3dB={pw_sum['P3dB_dBm']:.1f} dBm)")
    ax.set_ylabel("Pout (dBm)", color="#dc2626")
    ax.set_xlabel(f"Input Pavs (dBm) @ {f_mid:.3f} GHz")
    ax.grid(True, alpha=0.3)
    ax3 = ax.twinx()
    ax3.plot(pv_x, pw_sum["pae_avs"], "b-s", lw=1.8, ms=4, label=f"PAE_avs (Peak {max(pw_sum['pae_avs']):.1f}%)")
    ax3.plot(pv_x, pw_sum["gain_t"], "g--^", lw=1.4, ms=3.5, label=f"Gain_T (Lin {pw_sum['lin_gain_dB']:.1f} dB)")
    ax3.axhline(60.0, color="#2563eb", ls=":", lw=1.0)
    ax3.set_ylabel("PAE (%) / Gain (dB)", color="#2563eb")
    ax.set_title(f"Power Compression Sweep @ {f_mid:.3f} GHz")
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax3.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, fontsize=6.9, loc="lower right")

    fig.suptitle(
        f"50 Ohm -> Pulled (Zs_opt, ZL_opt) Single-Stage >60% PAE PA | Surrogate vs ADS-Bridge {bridge.VERSION} (Zero Ideal Bias-Tee)",
        fontsize=12.0,
        fontweight="bold",
    )
    plot_path = out_dir / "pa60_pulled_match_report.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n[DONE] 50Ω 牵引匹配 + 单级 >60% 效率 PA 签核报告 -> {plot_path}", flush=True)
    print(json.dumps({
        "bom": report["bom"],
        "erc_all_pass": report["erc_all_pass"],
        "pulled_impedance_match": report["pulled_impedance_match"],
        "model_vs_ads_L3_gap": report["model_vs_ads_L3_gap"],
        "ads_L3_real_pcb_summary": report["ads_L3_real_pcb_summary"],
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
