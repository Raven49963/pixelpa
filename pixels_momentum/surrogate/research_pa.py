"""System-level PA predictions with the bias-network circuit models."""
from pathlib import Path
import numpy as np
import torch
from optimize_ga import build_freq_interp_weights
from train_full_pa_surrogate import FullPAActiveSurrogate, build_full_pa_features_torch, derive_complete_pa_metrics
from real_bias_cascade import (apply_real_bias_to_imn_s6, apply_real_bias_to_omn_s6, real_drain_bias_block_s, real_gate_bias_block_s)


def load_full_pa_active(checkpoint: Path, device: torch.device):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    models = []
    for sd in ck["models_state_dict"]:
        m = FullPAActiveSurrogate(
            in_dim=int(ck["in_dim"]),
            hidden=int(ck["hidden"]),
            n_blocks=int(ck["n_blocks"]),
        ).to(device)
        m.load_state_dict(sd)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models.append(m)
    return models


@torch.no_grad()
def evaluate_pa_from_s6(
    s_imn_raw: torch.Tensor,
    s_omn_raw: torch.Tensor,
    pa_models: list,
    sim_freqs_hz: np.ndarray,
    device: torch.device,
    spec: dict,
) -> dict:
    s_imn_raw = s_imn_raw.to(device)
    s_omn_raw = s_omn_raw.to(device)
    freqs_t = torch.tensor(sim_freqs_hz, dtype=torch.float64, device=device)
    s_gblock = real_gate_bias_block_s(freqs_t)
    s_dblock = real_drain_bias_block_s(freqs_t)
    s_imn = apply_real_bias_to_imn_s6(s_imn_raw, s_gblock)
    s_omn = apply_real_bias_to_omn_s6(s_omn_raw, s_dblock)

    f_eval_ghz = np.asarray(spec["f_eval_ghz"], dtype=np.float64)
    f1 = f_eval_ghz * 1e9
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

    g_av_imn = torch.clamp((si1[..., 2] ** 2 + si1[..., 3] ** 2) / torch.clamp(1.0 - gs1_r ** 2 - gs1_i ** 2, min=1e-3), 1e-3, 1.0)
    eta_omn = torch.clamp((so1[..., 2] ** 2 + so1[..., 3] ** 2) / torch.clamp(1.0 - gl1_r ** 2 - gl1_i ** 2, min=1e-3), 1e-3, 1.0)

    b, k = gs1_r.shape
    pavs_gen_t = torch.full((b, k), float(spec["pavs_gen_dbm"]), dtype=torch.float32, device=device)
    pavs_gate_t = pavs_gen_t + 10.0 * torch.log10(g_av_imn)
    fg = torch.tensor(f_eval_ghz, dtype=torch.float32, device=device).unsqueeze(0).expand(b, k)
    feats = build_full_pa_features_torch(
        fg, pavs_gate_t, gs1_r, gs1_i, gs2_r, gs2_i, gl1_r, gl1_i, gl2_r, gl2_i, gl3_r, gl3_i
    ).reshape(b * k, -1)

    s_imn_c = torch.stack([
        torch.complex(si1[..., 0], si1[..., 1]),
        torch.complex(si1[..., 2], si1[..., 3]),
        torch.complex(si1[..., 4], si1[..., 5]),
    ], dim=-1)
    n_m = len(pa_models)
    pa_st = torch.stack([m(feats) for m in pa_models], dim=0).reshape(n_m, b, k, 5)
    ms = derive_complete_pa_metrics(
        pa_st,
        pavs_gen_dbm=pavs_gen_t.unsqueeze(0).expand(n_m, -1, -1),
        s_imn_c=s_imn_c.unsqueeze(0).expand(n_m, -1, -1, -1),
        eta_omn=eta_omn.unsqueeze(0).expand(n_m, -1, -1),
    )
    pae = ms["PAE_avs_pct"].mean(dim=0).cpu().numpy()
    pout = ms["Pout_dBm"].mean(dim=0).cpu().numpy()
    s11 = ms["S11_PA_dB"].mean(dim=0).cpu().numpy()

    min_pae = pae.min(axis=1)
    avg_pae = pae.mean(axis=1)
    min_pout = pout.min(axis=1)
    max_s11 = s11.max(axis=1)

    return dict(avg_pae=avg_pae, min_pae=min_pae, min_pout=min_pout, max_s11=max_s11,
                pae_curve=pae, pout_curve=pout, s11_curve=s11)
