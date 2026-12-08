"""Physics-feature active PA ensemble and bias-network cascade for PixelPA V12."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from optimize_ga import build_freq_interp_weights
from real_bias_cascade import (
    apply_real_bias_to_imn_s6, apply_real_bias_to_omn_s6, real_drain_bias_block_s, real_gate_bias_block_s,
)
from train_active_pa_surrogate import ResMLPBlock


def build_v4_phys_features_torch(
    freq_ghz: torch.Tensor,
    pavs_dbm: torch.Tensor,
    gs1_r: torch.Tensor, gs1_i: torch.Tensor,
    gs2_r: torch.Tensor, gs2_i: torch.Tensor,
    gl1_r: torch.Tensor, gl1_i: torch.Tensor,
    gl2_r: torch.Tensor, gl2_i: torch.Tensor,
    gl3_r: torch.Tensor, gl3_i: torch.Tensor,
) -> torch.Tensor:
    f_n = (freq_ghz - 2.45) / 0.35
    p_n = (pavs_dbm - 27.0) / 5.0
    gs1_m2 = gs1_r**2 + gs1_i**2
    gs1_m = torch.sqrt(gs1_m2 + 1e-8)
    gs2_m = torch.sqrt(gs2_r**2 + gs2_i**2 + 1e-8)
    gl1_m2 = gl1_r**2 + gl1_i**2
    gl1_m = torch.sqrt(gl1_m2 + 1e-8)
    gl2_m2 = gl2_r**2 + gl2_i**2
    gl2_m = torch.sqrt(gl2_m2 + 1e-8)
    gl3_m2 = gl3_r**2 + gl3_i**2
    gl3_m = torch.sqrt(gl3_m2 + 1e-8)

    # Exact time-shift invariant harmonic phase products!
    # 1) Gl1^2 * conj(Gl2) (Class-J / 2nd harmonic waveform alignment)
    gl1_sq_r = gl1_r**2 - gl1_i**2
    gl1_sq_i = 2.0 * gl1_r * gl1_i
    h12_r = gl1_sq_r * gl2_r + gl1_sq_i * gl2_i
    h12_i = gl1_sq_i * gl2_r - gl1_sq_r * gl2_i
    # 2) Gl1^3 * conj(Gl3) (Class-F / 3rd harmonic waveform alignment)
    gl1_cu_r = gl1_sq_r * gl1_r - gl1_sq_i * gl1_i
    gl1_cu_i = gl1_sq_r * gl1_i + gl1_sq_i * gl1_r
    h13_r = gl1_cu_r * gl3_r + gl1_cu_i * gl3_i
    h13_i = gl1_cu_i * gl3_r - gl1_cu_r * gl3_i
    # 3) Gs1^2 * conj(Gs2) (Input 2nd harmonic alignment)
    gs1_sq_r = gs1_r**2 - gs1_i**2
    gs1_sq_i = 2.0 * gs1_r * gs1_i
    hs12_r = gs1_sq_r * gs2_r + gs1_sq_i * gs2_i
    hs12_i = gs1_sq_i * gs2_r - gs1_sq_r * gs2_i
    # 4) Gs1 * Gl1 (Bilateral input-output coupling)
    hsl_r = gs1_r * gl1_r - gs1_i * gl1_i
    hsl_i = gs1_r * gl1_i + gs1_i * gl1_r
    # 5) 1 / (1 - |Gl1|^2) & 1 / (1 - |Gs1|^2) (Smith-chart hyperbolic radial stretch!)
    inv_l1 = 1.0 / torch.clamp(1.0 - gl1_m2, min=0.05) - 1.0
    inv_s1 = 1.0 / torch.clamp(1.0 - gs1_m2, min=0.05) - 1.0

    return torch.stack([
        f_n, p_n, p_n**2,
        gs1_r, gs1_i, gs1_m, gs1_m2,
        gs2_r, gs2_i, gs2_m,
        gl1_r, gl1_i, gl1_m, gl1_m2,
        gl2_r, gl2_i, gl2_m, gl2_m2,
        gl3_r, gl3_i, gl3_m, gl3_m2,
        h12_r, h12_i, h13_r, h13_i,
        hs12_r, hs12_i, hsl_r, hsl_i,
        inv_l1, inv_s1,
    ], dim=-1)  # 32-dim!


class FullPAActiveSurrogateV4Phys(nn.Module):
    """Upgraded 32-dim Physics-Invariant Active PA Surrogate outputting [Pdel_dBm, Pdc_W, Pin_W, Gin_re, Gin_im, HD2_dBc, HD3_dBc]."""

    def __init__(self, in_dim: int = 32, hidden: int = 384, n_blocks: int = 5, dropout: float = 0.03):
        super().__init__()
        self.in_dim = in_dim
        self.hidden = hidden
        self.n_blocks = n_blocks
        self.dropout = dropout
        self.register_buffer("x_mean", torch.zeros(1, in_dim))
        self.register_buffer("x_std", torch.ones(1, in_dim))
        self.stem = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.blocks = nn.Sequential(*[ResMLPBlock(hidden, dropout=dropout) for _ in range(n_blocks)])
        self.head = nn.Linear(hidden, 7)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = (x - self.x_mean) / torch.clamp(self.x_std, min=1e-4)
        raw = self.head(self.blocks(self.stem(xn)))
        pdel_dbm = 37.5 + 10.0 * raw[..., 0]
        pdc_w = F.softplus(raw[..., 1] + 2.2) * 5.0 + 0.3
        pin_w = F.softplus(raw[..., 2] + 0.1) * 0.5 + 1e-4
        # Isotropic radial Poincaré/tanh disk mapping for Gamma_in (strictly |Gin| < 0.985, rotationally equivariant!)
        vr, vi = raw[..., 3], raw[..., 4]
        vmag = torch.sqrt(vr**2 + vi**2 + 1e-8)
        rmap = 0.985 * torch.tanh(0.65 * vmag) / vmag
        gin_r = vr * rmap
        gin_i = vi * rmap
        hd2_dbc = -22.0 + 18.0 * raw[..., 5]
        hd3_dbc = -30.0 + 20.0 * raw[..., 6]
        return torch.stack([pdel_dbm, pdc_w, pin_w, gin_r, gin_i, hd2_dbc, hd3_dbc], dim=-1)


@torch.no_grad()
def evaluate_pa_v4_from_s6(
    s_imn_raw: torch.Tensor,
    s_omn_raw: torch.Tensor,
    v4_models: list,
    sim_freqs_hz: np.ndarray,
    device: torch.device,
    f_eval_ghz: list[float] | np.ndarray,
    pavs_gen_dbm: float = 29.0,
) -> dict:
    """Fast GPU evaluation using upgraded Active PA Surrogate v4 (returns PAE_avs, DE, Pout, S11_LS, HD2, HD3, Gain_T)."""
    s_imn_raw = s_imn_raw.to(device).float()
    s_omn_raw = s_omn_raw.to(device).float()
    freqs_t = torch.tensor(sim_freqs_hz, dtype=torch.float64, device=device)
    s_imn = apply_real_bias_to_imn_s6(s_imn_raw, real_gate_bias_block_s(freqs_t))
    s_omn = apply_real_bias_to_omn_s6(s_omn_raw, real_drain_bias_block_s(freqs_t))

    f_ev = np.asarray(f_eval_ghz, dtype=np.float64)
    f1 = f_ev * 1e9
    f2 = np.minimum(2.0 * f1, sim_freqs_hz[-1])
    f3 = np.minimum(3.0 * f1, sim_freqs_hz[-1])

    def interp(s_bf6, fa):
        lo, hi, a = build_freq_interp_weights(sim_freqs_hz, fa)
        lo_t = torch.tensor(lo, dtype=torch.long, device=device)
        hi_t = torch.tensor(hi, dtype=torch.long, device=device)
        a_t = torch.tensor(a, dtype=torch.float32, device=device).view(1, -1, 1)
        return (1.0 - a_t) * s_bf6[:, lo_t, :] + a_t * s_bf6[:, hi_t, :]

    si1, si2 = interp(s_imn, f1), interp(s_imn, f2)
    so1, so2, so3 = interp(s_omn, f1), interp(s_omn, f2), interp(s_omn, f3)

    gs1_r, gs1_i = si1[..., 4], si1[..., 5]
    gs2_r, gs2_i = si2[..., 4], si2[..., 5]
    gl1_r, gl1_i = so1[..., 0], so1[..., 1]
    gl2_r, gl2_i = so2[..., 0], so2[..., 1]
    gl3_r, gl3_i = so3[..., 0], so3[..., 1]

    g_av_imn = torch.clamp((si1[..., 2]**2 + si1[..., 3]**2) / torch.clamp(1.0 - gs1_r**2 - gs1_i**2, min=1e-3), 1e-3, 1.0)
    eta_omn = torch.clamp((so1[..., 2]**2 + so1[..., 3]**2) / torch.clamp(1.0 - gl1_r**2 - gl1_i**2, min=1e-3), 1e-3, 1.0)
    # 2nd/3rd harmonic OMN power transmission factor (dB) to convert drain-pin HD2/HD3 -> 50-Ohm load HD2/HD3!
    eta_omn_2 = torch.clamp((so2[..., 2]**2 + so2[..., 3]**2) / torch.clamp(1.0 - gl2_r**2 - gl2_i**2, min=1e-4), 1e-5, 1.0)
    eta_omn_3 = torch.clamp((so3[..., 2]**2 + so3[..., 3]**2) / torch.clamp(1.0 - gl3_r**2 - gl3_i**2, min=1e-4), 1e-5, 1.0)

    b, k = gs1_r.shape
    pavs_gen_t = torch.full((b, k), float(pavs_gen_dbm), dtype=torch.float32, device=device)
    pavs_gate_t = pavs_gen_t + 10.0 * torch.log10(g_av_imn)
    fg = torch.tensor(f_ev, dtype=torch.float32, device=device).unsqueeze(0).expand(b, k)
    feats = build_v4_phys_features_torch(
        fg, pavs_gate_t, gs1_r, gs1_i, gs2_r, gs2_i, gl1_r, gl1_i, gl2_r, gl2_i, gl3_r, gl3_i
    ).reshape(b * k, -1)

    preds = torch.stack([m(feats) for m in v4_models], dim=0).mean(dim=0).view(b, k, 7)
    pdel_dbm, pdc_w, pin_dut_w = preds[..., 0], preds[..., 1], preds[..., 2]
    gin_dut = torch.complex(preds[..., 3], preds[..., 4])
    hd2_pin, hd3_pin = preds[..., 5], preds[..., 6]

    pdel_w = torch.pow(10.0, (pdel_dbm - 30.0) / 10.0)
    pout_w = pdel_w * eta_omn
    pout_dbm = 10.0 * torch.log10(torch.clamp(pout_w, min=1e-9)) + 30.0
    pavs_gen_w = torch.pow(10.0, (pavs_gen_t - 30.0) / 10.0)

    s11_i = torch.complex(si1[..., 0], si1[..., 1])
    s21_i = torch.complex(si1[..., 2], si1[..., 3])
    s22_i = torch.complex(si1[..., 4], si1[..., 5])
    denom = 1.0 - s22_i * gin_dut
    denom = torch.where(torch.abs(denom) > 1e-4, denom, denom + 1e-4)
    gamma_in_pa = s11_i + (s21_i * s21_i * gin_dut) / denom
    gamma_in_mag = torch.clamp(torch.abs(gamma_in_pa), min=1e-5, max=0.999)
    s11_pa_db = 20.0 * torch.log10(gamma_in_mag)
    pin_pa_w = pavs_gen_w * torch.clamp(1.0 - gamma_in_mag**2, min=1e-4)

    de_pct = 100.0 * pout_w / torch.clamp(pdc_w, min=0.3)
    pae_avs_pct = 100.0 * (pout_w - pavs_gen_w) / torch.clamp(pdc_w, min=0.3)
    pae_pa_pct = 100.0 * (pout_w - pin_pa_w) / torch.clamp(pdc_w, min=0.3)
    # Approximate load-plane HD2/HD3 incorporating OMN harmonic rejection ratio eta_omn_h / eta_omn!
    hd2_load = hd2_pin + 10.0 * torch.log10(eta_omn_2 / eta_omn)
    hd3_load = hd3_pin + 10.0 * torch.log10(eta_omn_3 / eta_omn)

    return {
        "pae_curve": pae_avs_pct.cpu().numpy(),
        "pae_pa_curve": pae_pa_pct.cpu().numpy(),
        "de_curve": de_pct.cpu().numpy(),
        "pout_curve": pout_dbm.cpu().numpy(),
        "s11_curve": s11_pa_db.cpu().numpy(),
        "hd2_curve": hd2_load.cpu().numpy(),
        "hd3_curve": hd3_load.cpu().numpy(),
        "avg_pae": pae_avs_pct.mean(dim=1).cpu().numpy(),
        "min_pae": pae_avs_pct.min(dim=1).values.cpu().numpy(),
        "avg_de": de_pct.mean(dim=1).cpu().numpy(),
        "min_pout": pout_dbm.min(dim=1).values.cpu().numpy(),
        "max_s11": s11_pa_db.max(dim=1).values.cpu().numpy(),
        "worst_hd2": hd2_load.max(dim=1).values.cpu().numpy(),
        "worst_hd3": hd3_load.max(dim=1).values.cpu().numpy(),
    }
