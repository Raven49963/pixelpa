# -*- coding: utf-8 -*-
"""
0.50 - 4.00 GHz (3-Octave, 8:1 Bandwidth) Single-Path Automated CG2H40010F PA Designer (v2).

Upgrades over v1 based on diagnostic bounds analysis:
  1. Physically matched OMN & IMN hybrid Chebyshev ladder ordering:
     - OMN starts with Series L_o1 right after drain DC-block (absorbing intrinsic C_ds instead of adding shunt C at drain!),
       followed by Shunt C_o1 -> Series L_o2 -> Shunt C_o2 -> [8x8 Pixel OMN] -> Series L_o3 -> Shunt C_o3.
     - IMN uses dual slope-equalizer (Shunt R_eqp+L_eqp + Series R_eqs||C_eqs) + 3-section LC + [8x8 Pixel IMN]
       to achieve deep broadband |S11| <= -10 dB and flat >10 dB transducer gain across all 3 octaves.
  2. Bileveloptimization (Memetic Pixel Search + 512-Trajectory Multi-Start Differentiable LCB Adam + E24 Discrete Polish):
     Eliminates noisy random-SMD fitness evaluation by gradient-optimizing continuous SMD ladders directly against cached
     multi-architecture 8x8 pixel S-parameters on GPU (~25 seconds total on RTX 5060 Ti).
"""

from argparse import ArgumentParser
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SURR_DIR = HERE.parent
PIXELS_ROOT = SURR_DIR.parent
sys.path.insert(0, str(SURR_DIR))
sys.path.insert(0, str(PIXELS_ROOT))

from train_uwb_0p5_4g_active_surrogate import UWBFullPAActiveSurrogate, build_uwb_pa_features_torch
from train_full_pa_surrogate import derive_complete_pa_metrics
from em_checkpoints import load_em_family
from optimize_ga import build_freq_interp_weights, crossover_and_mutate, random_valid_mask
from loss_fidelity_utils import (
    canonical_vflip_key,
    energy_preserving_s_aggregate,
    predict_single_tta_energy,
    write_dc_anchored_s2p_from_file,
)
from verify_candidates import write_touchstone_s2p
from real_bias_cascade import (
    cascade_2port_s,
    s2x2_to_s6_real,
    s6_to_s2x2_complex,
    series_z_smatrix,
    shunt_y_smatrix,
)

F_EVAL_GHZ = np.round(np.linspace(0.50, 4.00, 15), 3)

E24_BASE = np.array([
    1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,
    3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1,
], dtype=np.float64)


def make_e24_grid(lo: float, hi: float, allow_zero: bool = False) -> np.ndarray:
    vals = [0.0] if allow_zero and lo <= 0.0 else []
    lo_pos = max(lo, 0.10)
    for dec in (0.1, 1.0, 10.0, 100.0):
        for m in E24_BASE:
            v = round(float(m * dec), 3)
            if lo_pos - 1e-6 <= v <= hi + 1e-6:
                vals.append(v)
    return np.array(sorted(set(vals)), dtype=np.float64)


# 17 parameters (indices 0..15 are standard E24 commercial SMD values, index 16 is constant CW Pavs_dBm):
#  0: R_eqp_ohm  [22, 240]  Shunt equalizer R at rfin
#  1: L_eqp_nh   [2.0, 33]  Shunt equalizer series L
#  2: R_eqs_ohm  [0.0, 18]  Series RC high-pass equalizer R (0 = bypassed/shorted)
#  3: C_eqs_pf   [1.0, 15]  Series RC high-pass equalizer parallel C
#  4: L_i1_nh    [0.3, 12]  IMN sec-1 series L
#  5: C_i1_pf    [0.2, 10]  IMN sec-1 shunt C
#  6: L_i2_nh    [0.3, 10]  IMN sec-2 series L (before 8x8 pixel)
#  7: C_i2_pf    [0.2, 10]  IMN sec-2 shunt C (after 8x8 pixel)
#  8: L_i3_nh    [0.2, 6.8] IMN sec-3 series L (near gate)
#  9: C_i3_pf    [0.3, 12]  IMN sec-3 shunt C (near gate)
# 10: L_dchk_nh  [10, 39]   Drain Stage-1 RF choke / low-freq shunt L
# 11: L_o1_nh    [0.3, 8.2] OMN sec-1 series L (right after drain DC-block, absorbs C_ds!)
# 12: C_o1_pf    [0.2, 8.2] OMN sec-1 shunt C
# 13: L_o2_nh    [0.3, 10]  OMN sec-2 series L
# 14: C_o2_pf    [0.2, 8.2] OMN sec-2 shunt C (before 8x8 pixel)
# 15: C_o3_pf    [0.2, 6.8] OMN sec-3 shunt C (after 8x8 pixel at rfout)
# 16: Pavs_dbm   [27.5, 31.5] Constant CW generator drive power across 0.50-4.00 GHz
PARAM_SPEC = [
    ("R_eqp_ohm", 22.0, 240.0, False),
    ("L_eqp_nh", 2.0, 33.0, False),
    ("R_eqs_ohm", 0.0, 18.0, True),
    ("C_eqs_pf", 1.0, 15.0, False),
    ("L_i1_nh", 0.3, 12.0, False),
    ("C_i1_pf", 0.2, 10.0, False),
    ("L_i2_nh", 0.3, 10.0, False),
    ("C_i2_pf", 0.2, 10.0, False),
    ("L_i3_nh", 0.2, 6.8, False),
    ("C_i3_pf", 0.3, 12.0, False),
    ("L_dchk_nh", 10.0, 39.0, False),
    ("L_o1_nh", 0.3, 8.2, False),
    ("C_o1_pf", 0.2, 8.2, False),
    ("L_o2_nh", 0.3, 10.0, False),
    ("C_o2_pf", 0.2, 8.2, False),
    ("L_o3_nh", 0.0, 6.8, True),
    ("C_o3_pf", 0.2, 6.8, False),
    ("Pavs_dbm", 27.5, 31.5, False),
]


def z_smd_inductor(l_nh: torch.Tensor, w: torch.Tensor, high_current: bool = False) -> torch.Tensor:
    """Realistic Coilcraft 0402HP/0603CS RF inductor impedance (B, F) complex64 with ESR & C_par=0.030pF."""
    l_h = l_nh.unsqueeze(-1) * 1e-9
    r_esr = (0.18 + 0.005 * l_nh.unsqueeze(-1)) if high_current else (0.06 + 0.018 * l_nh.unsqueeze(-1))
    jw = torch.complex(torch.zeros_like(w), w).unsqueeze(0)
    z_rl = r_esr + jw * l_h
    y_tot = 1.0 / z_rl + jw * 0.030e-12
    return (1.0 / y_tot).to(torch.complex64)


def z_smd_capacitor(c_pf: torch.Tensor, w: torch.Tensor, r_esr: float = 0.10, l_esl_nh: float = 0.10) -> torch.Tensor:
    """Realistic 0402 RF Hi-Q NP0/ATC capacitor impedance (B, F) complex64 with ESR & ESL."""
    c_f = c_pf.unsqueeze(-1) * 1e-12
    jw = torch.complex(torch.zeros_like(w), w).unsqueeze(0)
    z = r_esr + jw * (l_esl_nh * 1e-9) + 1.0 / (jw * c_f)
    return z.to(torch.complex64)


def build_fixed_uwb_bias_blocks(freqs_hz: np.ndarray, device: torch.device):
    w = torch.tensor(2.0 * math.pi * freqs_hz, dtype=torch.float64, device=device)
    jw = torch.complex(torch.zeros_like(w), w)

    # Broadband 470 pF RF DC-blocking capacitor (ESR=0.10 Ohm, ESL=0.08 nH)
    z_dcblk = (0.10 + jw * 0.08e-9 + 1.0 / (jw * 470e-12)).to(torch.complex64)
    s_dcblk = series_z_smatrix(z_dcblk)

    # Broadband damped dual-cap bypass: 220pF(0.10,0.10nH) || (10nF + 1.5 Ohm + 0.4nH)
    z_byp_hi = 0.10 + jw * 0.10e-9 + 1.0 / (jw * 220e-12)
    z_byp_lo = 1.50 + jw * 0.40e-9 + 1.0 / (jw * 10e-9)

    # Gate bias branch at gin: R_gbias=220 + L_gchk=18nH(0.384, Cpar=0.030pF) -> v_gbyp (|| R_gbus=10)
    y_gbyp = 1.0 / z_byp_hi + 1.0 / z_byp_lo + 1.0 / 10.0
    y_lg = 1.0 / (0.384 + jw * 18e-9) + jw * 0.030e-12
    z_gbranch = 220.0 + 1.0 / y_lg + 1.0 / y_gbyp
    s_gbias_shunt = shunt_y_smatrix((1.0 / z_gbranch).to(torch.complex64))
    s_gate_post = cascade_2port_s(s_dcblk, s_gbias_shunt)

    # Drain bias Stage-2 + bypass + bus: [(0.15 + jw*120nH) || 150 Ohm] -> v_dbyp
    y_dbyp = 1.0 / z_byp_hi + 1.0 / z_byp_lo + 1.0 / (jw * 200e-9)
    y_dchk2 = 1.0 / (0.15 + jw * 120e-9) + 1.0 / 150.0
    z_dstage2 = (1.0 / y_dchk2 + 1.0 / y_dbyp).to(torch.complex64)

    return w, s_dcblk, s_gate_post, z_dstage2


class HybridUWBEvaluatorV2:
    def __init__(self, em_families: list, pa_models: list, sim_freqs_hz: np.ndarray, device: torch.device):
        self.em_families = em_families
        self.pa_models = pa_models
        self.sim_freqs_hz = sim_freqs_hz
        self.device = device
        self.f_eval_ghz = F_EVAL_GHZ

        self.w_all, self.s_dcblk, self.s_gate_post, self.z_dstage2 = build_fixed_uwb_bias_blocks(sim_freqs_hz, device)

        f1 = self.f_eval_ghz * 1e9
        f2 = np.minimum(2.0 * f1, sim_freqs_hz[-1])
        f3 = np.minimum(3.0 * f1, sim_freqs_hz[-1])
        for tag, fa in (("1", f1), ("2", f2), ("3", f3)):
            lo, hi, a = build_freq_interp_weights(sim_freqs_hz, fa)
            setattr(self, f"lo_{tag}", torch.tensor(lo, dtype=torch.long, device=device))
            setattr(self, f"hi_{tag}", torch.tensor(hi, dtype=torch.long, device=device))
            setattr(self, f"a_{tag}", torch.tensor(a, dtype=torch.float32, device=device).view(1, -1, 1))
        self.f_eval_t = torch.tensor(self.f_eval_ghz, dtype=torch.float32, device=device)

        self.p_lo = torch.tensor([b[1] for b in PARAM_SPEC], dtype=torch.float32, device=device)
        self.p_hi = torch.tensor([b[2] for b in PARAM_SPEC], dtype=torch.float32, device=device)

    def _interp(self, s_bf6: torch.Tensor, tag: str) -> torch.Tensor:
        lo, hi, a = getattr(self, f"lo_{tag}"), getattr(self, f"hi_{tag}"), getattr(self, f"a_{tag}")
        return (1.0 - a) * s_bf6[:, lo, :] + a * s_bf6[:, hi, :]

    def cascade_hybrid_networks(self, s_imn_pix_bf6: torch.Tensor, s_omn_pix_bf6: torch.Tensor, theta: torch.Tensor):
        b, nf, _ = s_imn_pix_bf6.shape
        w = self.w_all

        r_eqp, l_eqp, r_eqs, c_eqs = theta[:, 0], theta[:, 1], theta[:, 2], theta[:, 3]
        l_i1, c_i1, l_i2, c_i2, l_i3, c_i3 = theta[:, 4], theta[:, 5], theta[:, 6], theta[:, 7], theta[:, 8], theta[:, 9]
        l_dchk = theta[:, 10]
        l_o1, c_o1, l_o2, c_o2, l_o3, c_o3 = theta[:, 11], theta[:, 12], theta[:, 13], theta[:, 14], theta[:, 15], theta[:, 16]

        # IMN: Shunt(R_eqp+L_eqp) -> Series(R_eqs||C_eqs) -> Ser(L_i1) -> Shu(C_i1) -> Ser(L_i2) -> Pixel_IMN -> Shu(C_i2) -> Ser(L_i3) -> Shu(C_i3) -> GatePost
        z_eqp = r_eqp.unsqueeze(-1).to(torch.complex64) + z_smd_inductor(l_eqp, w)
        s_eqp = shunt_y_smatrix(1.0 / z_eqp)

        # Series parallel-(R_eqs || C_eqs): when R_eqs -> 0, Z_eqs -> 0 cleanly!
        z_ceqs = z_smd_capacitor(c_eqs, w)
        r_s = r_eqs.unsqueeze(-1).to(torch.complex64)
        z_eqs = (r_s * z_ceqs) / (r_s + z_ceqs + 1e-6)
        s_eqs = series_z_smatrix(z_eqs)

        si = cascade_2port_s(s_eqp, s_eqs)
        si = cascade_2port_s(si, series_z_smatrix(z_smd_inductor(l_i1, w)))
        si = cascade_2port_s(si, shunt_y_smatrix(1.0 / z_smd_capacitor(c_i1, w)))
        si = cascade_2port_s(si, series_z_smatrix(z_smd_inductor(l_i2, w)))
        si = cascade_2port_s(si, s6_to_s2x2_complex(s_imn_pix_bf6))
        si = cascade_2port_s(si, shunt_y_smatrix(1.0 / z_smd_capacitor(c_i2, w)))
        si = cascade_2port_s(si, series_z_smatrix(z_smd_inductor(l_i3, w)))
        si = cascade_2port_s(si, shunt_y_smatrix(1.0 / z_smd_capacitor(c_i3, w)))
        si = cascade_2port_s(si, self.s_gate_post.unsqueeze(0).expand(b, nf, 2, 2))

        # OMN: DrainBias(L_dchk) -> DCBlk -> Ser(L_o1) -> Shu(C_o1) -> Ser(L_o2) -> Shu(C_o2) -> Pixel_OMN -> Shu(C_o3)
        z_dbias = z_smd_inductor(l_dchk, w, high_current=True) + self.z_dstage2.unsqueeze(0)
        so = cascade_2port_s(shunt_y_smatrix(1.0 / z_dbias), self.s_dcblk.unsqueeze(0).expand(b, nf, 2, 2))
        so = cascade_2port_s(so, series_z_smatrix(z_smd_inductor(l_o1, w)))
        so = cascade_2port_s(so, shunt_y_smatrix(1.0 / z_smd_capacitor(c_o1, w)))
        so = cascade_2port_s(so, series_z_smatrix(z_smd_inductor(l_o2, w)))
        so = cascade_2port_s(so, shunt_y_smatrix(1.0 / z_smd_capacitor(c_o2, w)))
        so = cascade_2port_s(so, s6_to_s2x2_complex(s_omn_pix_bf6))
        z_lo3 = torch.where(
            (l_o3 > 1e-4).unsqueeze(-1),
            z_smd_inductor(torch.clamp(l_o3, min=1e-4), w),
            torch.zeros((b, nf), dtype=torch.complex64, device=self.device),
        )
        so = cascade_2port_s(so, series_z_smatrix(z_lo3))
        so = cascade_2port_s(so, shunt_y_smatrix(1.0 / z_smd_capacitor(c_o3, w)))

        return s2x2_to_s6_real(si), s2x2_to_s6_real(so)

    def cascade_pure_pixel_only(self, s_imn_pix_bf6: torch.Tensor, s_omn_pix_bf6: torch.Tensor, l_dchk_nh: float = 22.0):
        b, nf, _ = s_imn_pix_bf6.shape
        si = cascade_2port_s(s6_to_s2x2_complex(s_imn_pix_bf6), self.s_gate_post.unsqueeze(0).expand(b, nf, 2, 2))
        ld = torch.full((b,), l_dchk_nh, dtype=torch.float32, device=self.device)
        z_dbias = z_smd_inductor(ld, self.w_all, high_current=True) + self.z_dstage2.unsqueeze(0)
        so = cascade_2port_s(cascade_2port_s(shunt_y_smatrix(1.0 / z_dbias), self.s_dcblk.unsqueeze(0).expand(b, nf, 2, 2)), s6_to_s2x2_complex(s_omn_pix_bf6))
        return s2x2_to_s6_real(si), s2x2_to_s6_real(so)

    def eval_cascaded_s(self, si_bf6: torch.Tensor, so_bf6: torch.Tensor, pavs_gen_1d: torch.Tensor) -> dict:
        si1, si2 = self._interp(si_bf6, "1"), self._interp(si_bf6, "2")
        so1, so2, so3 = self._interp(so_bf6, "1"), self._interp(so_bf6, "2"), self._interp(so_bf6, "3")

        gs1_r, gs1_i = si1[..., 4], si1[..., 5]
        gs2_r, gs2_i = si2[..., 4], si2[..., 5]
        gl1_r, gl1_i = so1[..., 0], so1[..., 1]
        gl2_r, gl2_i = so2[..., 0], so2[..., 1]
        gl3_r, gl3_i = so3[..., 0], so3[..., 1]

        g_av_imn = torch.clamp((si1[..., 2] ** 2 + si1[..., 3] ** 2) / torch.clamp(1.0 - gs1_r ** 2 - gs1_i ** 2, min=1e-3), min=1e-3, max=1.0)
        eta_omn = torch.clamp((so1[..., 2] ** 2 + so1[..., 3] ** 2) / torch.clamp(1.0 - gl1_r ** 2 - gl1_i ** 2, min=1e-3), min=1e-3, max=1.0)

        b, k = gs1_r.shape
        pavs_gen_bk = pavs_gen_1d.view(b, 1).expand(b, k)
        pavs_gate_bk = torch.clamp(pavs_gen_bk + 10.0 * torch.log10(g_av_imn), min=17.5, max=33.2)
        fg = self.f_eval_t.unsqueeze(0).expand(b, k)

        feats = build_uwb_pa_features_torch(
            fg, pavs_gate_bk, gs1_r, gs1_i, gs2_r, gs2_i, gl1_r, gl1_i, gl2_r, gl2_i, gl3_r, gl3_i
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
            pavs_gen_dbm=pavs_gen_bk.unsqueeze(0).expand(n_m, -1, -1),
            s_imn_c=s_imn_c.unsqueeze(0).expand(n_m, -1, -1, -1),
            eta_omn=eta_omn.unsqueeze(0).expand(n_m, -1, -1),
        )
        return {
            "PAE_avs_pct": ms["PAE_avs_pct"].mean(dim=0),
            "PAE_pct": ms["PAE_pct"].mean(dim=0),
            "DE_pct": ms["DE_pct"].mean(dim=0),
            "Pout_dBm": ms["Pout_dBm"].mean(dim=0),
            "Gain_T_dB": ms["Gain_T_dB"].mean(dim=0),
            "S11_PA_dB": ms["S11_PA_dB"].mean(dim=0),
            "Pavs_gate_dBm": pavs_gate_bk,
            "eta_omn": eta_omn,
            "g_av_imn": g_av_imn,
        }


def compute_uwb_objective_torch(res: dict) -> torch.Tensor:
    pout = res["Pout_dBm"]
    pae = res["PAE_avs_pct"]
    s11 = res["S11_PA_dB"]
    gt = res["Gain_T_dB"]
    eta_o = res["eta_omn"]
    pav_g = res["Pavs_gate_dBm"]

    # Smooth log-sum-exp approximations of min/max so Adam gradients flow across ALL worst-case frequencies!
    tau = 0.25
    soft_min_pout = -tau * torch.logsumexp(-pout / tau, dim=1)
    soft_max_s11 = 1.0 * torch.logsumexp(s11 / 1.0, dim=1)
    soft_min_pae = -2.0 * torch.logsumexp(-pae / 2.0, dim=1)
    avg_pae = pae.mean(dim=1)
    min_gt = gt.min(dim=1).values
    gt_rip = gt.max(dim=1).values - min_gt

    pen_pout = torch.relu(40.15 - pout).mean(dim=1) * 45.0 + torch.relu(40.05 - soft_min_pout) * 55.0
    pen_s11 = torch.relu(s11 - (-10.2)).mean(dim=1) * 8.0 + torch.relu(soft_max_s11 - (-9.8)) * 12.0
    pen_gt = torch.relu(10.0 - min_gt) * 16.0 + torch.relu(gt_rip - 1.8) * 10.0
    pen_pae = torch.relu(45.0 - soft_min_pae) * 3.0
    pen_gate = torch.relu(pav_g - 31.6).mean(dim=1) * 22.0 + torch.relu(19.5 - pav_g).mean(dim=1) * 15.0
    pen_eta = torch.relu(0.85 - eta_o).mean(dim=1) * 35.0

    reward = 0.62 * soft_min_pae + 0.38 * avg_pae + 1.2 * torch.clamp(soft_min_pout - 40.0, max=1.5) - 0.8 * gt_rip
    return reward - (pen_pout + pen_s11 + pen_gt + pen_pae + pen_gate + pen_eta)


def snap_theta_to_e24(theta_1d: np.ndarray) -> np.ndarray:
    snapped = theta_1d.copy()
    for i, (pname, lo, hi, allow_z) in enumerate(PARAM_SPEC):
        if pname == "Pavs_dbm":
            snapped[i] = round(float(np.clip(theta_1d[i], lo, hi)), 2)
        else:
            grid = make_e24_grid(lo, hi, allow_zero=allow_z)
            snapped[i] = float(grid[np.argmin(np.abs(grid - theta_1d[i]))])
    return snapped


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=HERE / "design_run_v1")
    parser.add_argument("--n-pix-pairs", type=int, default=96)
    parser.add_argument("--n-restarts", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    ckpt_specs = [
        ("v5_uwb", HERE / "surrogate_v5_uwb_0p5_4g.pt"),
        ("v5_losscalib", SURR_DIR / "surrogate_ensemble_v5_losscalib.pt"),
        ("v3_losscalib", SURR_DIR / "surrogate_ensemble_v3_losscalib.pt"),
        ("v4_rational", SURR_DIR / "surrogate_ensemble_v4_rational.pt"),
        ("v4_cayley", SURR_DIR / "surrogate_ensemble_v4_cayley.pt"),
    ]
    em_families = []
    sim_freqs_hz = None
    for fname, cp in ckpt_specs:
        if cp.exists():
            ms, fh = load_em_family(cp, device)
            em_families.append((fname, ms))
            sim_freqs_hz = fh
    print(f"[Init] Loaded {len(em_families)} EM families ({sum(len(x[1]) for x in em_families)} models) on {device}", flush=True)

    pa_ckpt = torch.load(HERE / "full_pa_uwb_0p5_4g_surrogate.pt", map_location="cpu", weights_only=True)
    pa_models = []
    for sd in pa_ckpt["models_state_dict"]:
        m = UWBFullPAActiveSurrogate(in_dim=int(pa_ckpt["in_dim"]), hidden=int(pa_ckpt["hidden"]), n_blocks=int(pa_ckpt["n_blocks"])).to(device)
        m.load_state_dict(sd)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        pa_models.append(m)

    ev = HybridUWBEvaluatorV2(em_families, pa_models, sim_freqs_hz, device)
    fast_em = em_families[0][1]

    @torch.no_grad()
    def predict_fast_s(masks_np: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(masks_np.astype(np.float32)).to(device)
        st = torch.stack([predict_single_tta_energy(m, x, use_tta=False) for m in fast_em], dim=0)
        return energy_preserving_s_aggregate(st)

    # 1. Pure-Pixel Baseline
    p_pop = 128
    b_imn = np.stack([random_valid_mask(8, rng) for _ in range(p_pop)])
    b_omn = np.stack([random_valid_mask(8, rng) for _ in range(p_pop)])
    b_pav = rng.uniform(27.5, 31.0, size=p_pop).astype(np.float32)
    best_pure_info, best_pure_score = None, -1e9
    for _ in range(30):
        with torch.no_grad():
            si_tot, so_tot = ev.cascade_pure_pixel_only(predict_fast_s(b_imn), predict_fast_s(b_omn))
            res_p = ev.eval_cascaded_s(si_tot, so_tot, torch.tensor(b_pav, device=device))
            sc_p = compute_uwb_objective_torch(res_p).cpu().numpy()
        bi = int(np.argmax(sc_p))
        if sc_p[bi] > best_pure_score:
            best_pure_score = float(sc_p[bi])
            best_pure_info = {
                "Pavs_dBm": round(float(b_pav[bi]), 2),
                "min_Pout_dBm": round(float(res_p["Pout_dBm"][bi].min()), 2),
                "min_PAE_avs_pct": round(float(res_p["PAE_avs_pct"][bi].min()), 2),
                "avg_PAE_avs_pct": round(float(res_p["PAE_avs_pct"][bi].mean()), 2),
                "max_S11_dB": round(float(res_p["S11_PA_dB"][bi].max()), 2),
                "min_Gain_T_dB": round(float(res_p["Gain_T_dB"][bi].min()), 2),
                "Gain_ripple_dB": round(float(res_p["Gain_T_dB"][bi].max() - res_p["Gain_T_dB"][bi].min()), 2),
            }
        order = np.argsort(-sc_p)
        elites = order[:24]
        ni, no, npav = [b_imn[i].copy() for i in elites], [b_omn[i].copy() for i in elites], [b_pav[i] for i in elites]
        while len(ni) < p_pop:
            p1, p2 = int(rng.choice(order[:64])), int(rng.choice(order[:64]))
            ni.append(crossover_and_mutate(b_imn[p1], b_imn[p2], rng, mut_rate=0.14))
            no.append(crossover_and_mutate(b_omn[p1], b_omn[p2], rng, mut_rate=0.14))
            npav.append(float(np.clip(0.5 * (b_pav[p1] + b_pav[p2]) + rng.normal(0.0, 0.4), 26.5, 31.5)))
        b_imn, b_omn, b_pav = np.stack(ni), np.stack(no), np.array(npav, dtype=np.float32)
    print(f"[Baseline Pure-Pixel Ceiling] {best_pure_info}", flush=True)

    # 2. Screen a diverse bank of low-loss, smooth-phase 8x8 pixel pairs (trust-region filtered!)
    print(f"[Stage A] Screening 512 diverse 8x8 pixel masks for low insertion loss & low cross-family EM variance...", flush=True)
    pool_masks = []
    seen_k = set()
    while len(pool_masks) < 320:
        m = random_valid_mask(8, rng)
        k = canonical_vflip_key(m)
        if k not in seen_k and 18 <= int(m.sum()) <= 46:
            seen_k.add(k)
            pool_masks.append(m)
    pool_np = np.stack(pool_masks)
    x_pool = torch.from_numpy(pool_np.astype(np.float32)).to(device)
    with torch.no_grad():
        f_preds = [
            energy_preserving_s_aggregate(torch.stack([predict_single_tta_energy(m, x_pool, use_tta=True) for m in ms], dim=0))
            for _, ms in em_families
        ]
        s_pool_ctr = energy_preserving_s_aggregate(torch.stack(f_preds[:3], dim=0))
        s_pool_std = torch.stack(f_preds, dim=0).std(dim=0, unbiased=False)
        # Score pixels for UWB suitability: smooth high transmission in 0.5-4.0 GHz + low cross-arch OOD uncertainty!
        m_uwb = (sim_freqs_hz >= 0.5e9) & (sim_freqs_hz <= 4.1e9)
        s21_m2 = s_pool_ctr[:, m_uwb, 2] ** 2 + s_pool_ctr[:, m_uwb, 3] ** 2
        s11_m2 = s_pool_ctr[:, m_uwb, 0] ** 2 + s_pool_ctr[:, m_uwb, 1] ** 2
        eta_px = (s21_m2 / torch.clamp(1.0 - s11_m2, min=0.08)).mean(dim=1)
        unc_px = s_pool_std[:, m_uwb, :].mean(dim=(1, 2))
        px_qual = (eta_px - 3.0 * unc_px).cpu().numpy()

    top_px = np.argsort(-px_qual)[:96]
    n_pairs = args.n_pix_pairs
    imn_idx = rng.choice(top_px, size=n_pairs, replace=True)
    omn_idx = rng.choice(top_px, size=n_pairs, replace=True)

    # Multi-start continuous Adam optimization: n_pairs * n_restarts trajectories in parallel on GPU!
    R = args.n_restarts
    B_tot = n_pairs * R
    si_rep = s_pool_ctr[imn_idx].repeat_interleave(R, dim=0)
    so_rep = s_pool_ctr[omn_idx].repeat_interleave(R, dim=0)

    u_init = torch.randn((B_tot, len(PARAM_SPEC)), dtype=torch.float32, device=device) * 0.9
    u_param = torch.nn.Parameter(u_init)
    opt = torch.optim.Adam([u_param], lr=0.08)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=320, eta_min=0.006)

    print(f"[Stage B1] Running 320-step GPU Adam over {B_tot} hybrid trajectories ({n_pairs} pixel pairs x {R} restarts)...", flush=True)
    for stp in range(1, 321):
        opt.zero_grad(set_to_none=True)
        th = ev.p_lo + (ev.p_hi - ev.p_lo) * torch.sigmoid(u_param)
        sit, sot = ev.cascade_hybrid_networks(si_rep, so_rep, th)
        rc = ev.eval_cascaded_s(sit, sot, th[:, -1])
        obj = compute_uwb_objective_torch(rc)
        (-obj.sum()).backward()
        opt.step()
        sched.step()
        if stp in (80, 160, 240, 320):
            bi = int(torch.argmax(obj))
            print(
                f"  [Adam {stp:03d}/320] best_obj={obj[bi].item():+6.2f} | "
                f"minPout={rc['Pout_dBm'][bi].min().item():.2f}dBm | "
                f"PAE_avs={rc['PAE_avs_pct'][bi].min().item():.1f}%..{rc['PAE_avs_pct'][bi].max().item():.1f}% (avg {rc['PAE_avs_pct'][bi].mean().item():.1f}%) | "
                f"maxS11={rc['S11_PA_dB'][bi].max().item():.2f}dB | "
                f"Gt={rc['Gain_T_dB'][bi].min().item():.2f}..{rc['Gain_T_dB'][bi].max().item():.2f}dB ({time.time()-t0:.1f}s)",
                flush=True,
            )

    # Select Top-24 distinct trajectories and run 5-Architecture LCB Polish + E24 Discrete Polish!
    with torch.no_grad():
        th_all = (ev.p_lo + (ev.p_hi - ev.p_lo) * torch.sigmoid(u_param)).cpu().numpy()
        obj_np = obj.detach().cpu().numpy()

    top_traj = np.argsort(-obj_np)[:24]
    k_cand = len(top_traj)
    cand_imn_idx = imn_idx[top_traj // R]
    cand_omn_idx = omn_idx[top_traj // R]
    cand_imn = pool_np[cand_imn_idx]
    cand_omn = pool_np[cand_omn_idx]

    fam_si_sub = [fp[cand_imn_idx] for fp in f_preds]
    fam_so_sub = [fp[cand_omn_idx] for fp in f_preds]
    s_imn_center = s_pool_ctr[cand_imn_idx]
    s_omn_center = s_pool_ctr[cand_omn_idx]

    u_sub = torch.nn.Parameter(u_param.detach()[top_traj].clone())
    opt2 = torch.optim.Adam([u_sub], lr=0.035)
    for _ in range(160):
        opt2.zero_grad(set_to_none=True)
        th = ev.p_lo + (ev.p_hi - ev.p_lo) * torch.sigmoid(u_sub)
        f_objs = [compute_uwb_objective_torch(ev.eval_cascaded_s(*ev.cascade_hybrid_networks(fsi, fso, th), th[:, -1])) for fsi, fso in zip(fam_si_sub, fam_so_sub)]
        f_st = torch.stack(f_objs, dim=0)
        rc = ev.eval_cascaded_s(*ev.cascade_hybrid_networks(s_imn_center, s_omn_center, th), th[:, -1])
        oc = compute_uwb_objective_torch(rc)
        lcb = 0.55 * oc + 0.30 * f_st.mean(dim=0) + 0.15 * f_st.min(dim=0).values - 0.35 * f_st.std(dim=0, unbiased=False)
        (-lcb.sum()).backward()
        opt2.step()

    with torch.no_grad():
        th_cont = (ev.p_lo + (ev.p_hi - ev.p_lo) * torch.sigmoid(u_sub)).cpu().numpy()
    snapped_thetas = np.stack([snap_theta_to_e24(th_cont[i]) for i in range(k_cand)]).astype(np.float32)

    @torch.no_grad()
    def eval_lcb_batch(th_np):
        th_t = torch.from_numpy(th_np.astype(np.float32)).to(device)
        sit, sot = ev.cascade_hybrid_networks(s_imn_center, s_omn_center, th_t)
        rc = ev.eval_cascaded_s(sit, sot, th_t[:, -1])
        oc = compute_uwb_objective_torch(rc)
        f_pae, f_pout, f_s11, f_objs = [], [], [], []
        for fsi, fso in zip(fam_si_sub, fam_so_sub):
            fsit, fsot = ev.cascade_hybrid_networks(fsi, fso, th_t)
            rf = ev.eval_cascaded_s(fsit, fsot, th_t[:, -1])
            f_pae.append(rf["PAE_avs_pct"])
            f_pout.append(rf["Pout_dBm"])
            f_s11.append(rf["S11_PA_dB"])
            f_objs.append(compute_uwb_objective_torch(rf))
        f_st = torch.stack(f_objs, dim=0)
        pae_std = torch.stack(f_pae, dim=0).std(dim=0, unbiased=False)
        pout_std = torch.stack(f_pout, dim=0).std(dim=0, unbiased=False)
        s11_std = torch.stack(f_s11, dim=0).std(dim=0, unbiased=False)
        lcb = 0.55 * oc + 0.30 * f_st.mean(dim=0) + 0.15 * f_st.min(dim=0).values - 0.40 * pae_std.mean(dim=1)
        return lcb.cpu().numpy(), rc, pae_std.cpu().numpy(), pout_std.cpu().numpy(), s11_std.cpu().numpy()

    # 2 sweeps of greedy E24 neighbor polish
    for _ in range(2):
        for p_idx in range(len(PARAM_SPEC)):
            pname, lo_p, hi_p, allow_z = PARAM_SPEC[p_idx]
            grid = np.round(np.arange(lo_p, hi_p + 0.001, 0.05), 2) if pname == "Pavs_dbm" else make_e24_grid(lo_p, hi_p, allow_zero=allow_z)
            base_lcb, _, _, _, _ = eval_lcb_batch(snapped_thetas)
            for delta in (-2, -1, 1, 2):
                trial = snapped_thetas.copy()
                for c_i in range(k_cand):
                    pos = int(np.argmin(np.abs(grid - snapped_thetas[c_i, p_idx])))
                    trial[c_i, p_idx] = float(grid[int(np.clip(pos + delta, 0, len(grid) - 1))])
                tr_lcb, _, _, _, _ = eval_lcb_batch(trial)
                imp = tr_lcb > base_lcb + 1e-4
                snapped_thetas[imp, p_idx] = trial[imp, p_idx]
                base_lcb = np.maximum(base_lcb, tr_lcb)

    final_lcb, rc_all, pae_std_all, pout_std_all, s11_std_all = eval_lcb_batch(snapped_thetas)
    win = int(np.argmax(final_lcb))
    win_imn = cand_imn[win]
    win_omn = cand_omn[win]
    win_theta = snapped_thetas[win]
    params_dict = {PARAM_SPEC[i][0]: round(float(win_theta[i]), 3) for i in range(len(PARAM_SPEC))}

    np.save(out_dir / "best_imn_mask.npy", win_imn.astype(np.uint8))
    np.save(out_dir / "best_omn_mask.npy", win_omn.astype(np.uint8))

    s_imn_np = s_imn_center[win].cpu().numpy()
    s_omn_np = s_omn_center[win].cpu().numpy()
    raw_imn_s2p = out_dir / "pred_IMN_raw.s2p"
    raw_omn_s2p = out_dir / "pred_OMN_raw.s2p"
    pred_imn_s2p = out_dir / "pred_IMN.s2p"
    pred_omn_s2p = out_dir / "pred_OMN.s2p"
    write_touchstone_s2p(raw_imn_s2p, sim_freqs_hz, s_imn_np, comment="Surrogate Center Predicted IMN 8x8 Pixel (0.5-12 GHz)")
    write_touchstone_s2p(raw_omn_s2p, sim_freqs_hz, s_omn_np, comment="Surrogate Center Predicted OMN 8x8 Pixel (0.5-12 GHz)")
    write_dc_anchored_s2p_from_file(raw_imn_s2p, pred_imn_s2p)
    write_dc_anchored_s2p_from_file(raw_omn_s2p, pred_omn_s2p)

    pout_w = rc_all["Pout_dBm"][win].cpu().numpy()
    pae_avs_w = rc_all["PAE_avs_pct"][win].cpu().numpy()
    pae_pa_w = rc_all["PAE_pct"][win].cpu().numpy()
    de_w = rc_all["DE_pct"][win].cpu().numpy()
    gt_w = rc_all["Gain_T_dB"][win].cpu().numpy()
    s11_w = rc_all["S11_PA_dB"][win].cpu().numpy()
    pav_g_w = rc_all["Pavs_gate_dBm"][win].cpu().numpy()
    eta_o_w = rc_all["eta_omn"][win].cpu().numpy()

    np.savez(
        out_dir / "uwb_surrogate_predictions.npz",
        f_eval_ghz=F_EVAL_GHZ,
        freq_em_hz=sim_freqs_hz,
        s_imn_pixel=s_imn_np,
        s_omn_pixel=s_omn_np,
        pout_dbm=pout_w,
        pae_avs_pct=pae_avs_w,
        pae_pa_pct=pae_pa_w,
        de_pct=de_w,
        gain_t_db=gt_w,
        s11_pa_db=s11_w,
        pavs_gate_dbm=pav_g_w,
        eta_omn=eta_o_w,
        pae_std_pct=pae_std_all[win],
        pout_std_db=pout_std_all[win],
        s11_std_db=s11_std_all[win],
    )

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "band_ghz": [float(F_EVAL_GHZ[0]), float(F_EVAL_GHZ[-1])],
        "n_eval_freqs": len(F_EVAL_GHZ),
        "f_eval_ghz": F_EVAL_GHZ.tolist(),
        "pure_pixel_baseline_0p5_4g": best_pure_info,
        "hybrid_e24_parameters": params_dict,
        "imn_copper_pixels": int(win_imn.sum()),
        "omn_copper_pixels": int(win_omn.sum()),
        "surrogate_predicted_metrics": {
            "min_Pout_dBm": round(float(pout_w.min()), 2),
            "max_Pout_dBm": round(float(pout_w.max()), 2),
            "avg_Pout_dBm": round(float(pout_w.mean()), 2),
            "min_PAE_avs_pct": round(float(pae_avs_w.min()), 2),
            "max_PAE_avs_pct": round(float(pae_avs_w.max()), 2),
            "avg_PAE_avs_pct": round(float(pae_avs_w.mean()), 2),
            "avg_DE_pct": round(float(de_w.mean()), 2),
            "min_Gain_T_dB": round(float(gt_w.min()), 2),
            "max_Gain_T_dB": round(float(gt_w.max()), 2),
            "Gain_ripple_dB": round(float(gt_w.max() - gt_w.min()), 2),
            "max_S11_PA_dB": round(float(s11_w.max()), 2),
            "cross_arch_PAE_std_mean_pct": round(float(pae_std_all[win].mean()), 2),
            "cross_arch_Pout_std_mean_dB": round(float(pout_std_all[win].mean()), 3),
        },
        "per_freq_table": [
            {
                "f_ghz": float(F_EVAL_GHZ[i]),
                "Pout_dBm": round(float(pout_w[i]), 2),
                "PAE_avs_pct": round(float(pae_avs_w[i]), 2),
                "DE_pct": round(float(de_w[i]), 2),
                "Gain_T_dB": round(float(gt_w[i]), 2),
                "S11_PA_dB": round(float(s11_w[i]), 2),
                "Pavs_gate_dBm": round(float(pav_g_w[i]), 2),
            }
            for i in range(len(F_EVAL_GHZ))
        ],
    }
    (out_dir / "uwb_design_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== UWB 0.50-4.00 GHz Automated Hybrid PA Design Summary (v2) ===")
    print(json.dumps(summary["surrogate_predicted_metrics"], indent=2))
    print("E24 Parameters:", json.dumps(params_dict, indent=2))
    for row in summary["per_freq_table"]:
        print(
            f"  {row['f_ghz']:4.2f} GHz | Pout={row['Pout_dBm']:5.2f} dBm | "
            f"PAE_avs={row['PAE_avs_pct']:5.1f}% | DE={row['DE_pct']:5.1f}% | "
            f"Gain_T={row['Gain_T_dB']:5.2f} dB | S11={row['S11_PA_dB']:6.2f} dB",
            flush=True,
        )


if __name__ == "__main__":
    main()
