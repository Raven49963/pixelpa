"""Analytical line/stub cascade and optional 11-point surrogate optimizer."""

import math

import numpy as np
import torch
from real_bias_cascade import cascade_2port_s, s2x2_to_s6_real, s6_to_s2x2_complex

from .model import F, metrics, spectrum

LOW = [0.45, 0.2] * 8
HIGH = [3.8, 14.0] * 8


def mlin_s2x2_torch(w_mm: torch.Tensor, l_mm: torch.Tensor, freqs_hz: torch.Tensor) -> torch.Tensor:
    """Vectorized RO4350B (H=0.508mm, Er=3.66, TanD=0.0037) microstrip line 2-port S-matrix (B, F, 2, 2)."""
    u = torch.clamp(w_mm / 0.508, min=0.2)
    er = 3.66
    eeff = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) / torch.sqrt(1.0 + 12.0 / u)
    z0_lo = (60.0 / torch.sqrt(eeff)) * torch.log(8.0 / u + 0.25 * u)
    z0_hi = (120.0 * math.pi / torch.sqrt(eeff)) / (u + 1.393 + 0.667 * torch.log(u + 1.444))
    z0 = torch.where(u <= 1.0, z0_lo, z0_hi).unsqueeze(-1)  # (B, 1)
    eeff = eeff.unsqueeze(-1)
    f = freqs_hz.view(1, -1)  # (1, F)
    # Realistic copper + dielectric attenuation alpha (Np/m)
    alpha_d = (
        (math.pi * f / 2.99792458e8)
        * (er / (er - 1.0))
        * ((eeff - 1.0) / torch.sqrt(eeff))
        * 0.0037
    )
    rs = torch.sqrt(math.pi * f * 4e-7 * math.pi / 5.8e7)
    alpha_c = rs / (z0 * (w_mm.unsqueeze(-1) * 1e-3))
    beta = 2.0 * math.pi * f * torch.sqrt(eeff) / 2.99792458e8
    gamma_l = torch.complex(alpha_d + alpha_c, beta) * (l_mm.unsqueeze(-1) * 1e-3)
    ch = torch.cosh(gamma_l)
    sh = torch.sinh(gamma_l)
    Zref = 50.0
    denom = 2.0 * ch + (z0 / Zref + Zref / z0) * sh
    s11 = ((z0 / Zref - Zref / z0) * sh) / denom
    s21 = 2.0 / denom
    r0 = torch.stack([s11, s21], dim=-1)
    r1 = torch.stack([s21, s11], dim=-1)
    return torch.stack([r0, r1], dim=-2).to(torch.complex64)


def mloc_shunt_s2x2_torch(
    w_mm: torch.Tensor, l_mm: torch.Tensor, freqs_hz: torch.Tensor
) -> torch.Tensor:
    """Vectorized RO4350B open-circuit microstrip stub shunt 2-port S-matrix (B, F, 2, 2)."""
    u = torch.clamp(w_mm / 0.508, min=0.2)
    er = 3.66
    eeff = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) / torch.sqrt(1.0 + 12.0 / u)
    z0_lo = (60.0 / torch.sqrt(eeff)) * torch.log(8.0 / u + 0.25 * u)
    z0_hi = (120.0 * math.pi / torch.sqrt(eeff)) / (u + 1.393 + 0.667 * torch.log(u + 1.444))
    z0 = torch.where(u <= 1.0, z0_lo, z0_hi).unsqueeze(-1)
    eeff = eeff.unsqueeze(-1)
    f = freqs_hz.view(1, -1)
    alpha_d = (
        (math.pi * f / 2.99792458e8)
        * (er / (er - 1.0))
        * ((eeff - 1.0) / torch.sqrt(eeff))
        * 0.0037
    )
    rs = torch.sqrt(math.pi * f * 4e-7 * math.pi / 5.8e7)
    alpha_c = rs / (z0 * (w_mm.unsqueeze(-1) * 1e-3))
    beta = 2.0 * math.pi * f * torch.sqrt(eeff) / 2.99792458e8
    gamma_l = torch.complex(alpha_d + alpha_c, beta) * (l_mm.unsqueeze(-1) * 1e-3)
    y_stub = torch.tanh(gamma_l) / z0  # open-circuit stub Y = (1/Z0)*tanh(gamma*l)
    yn = y_stub * 50.0
    d = 2.0 + yn
    s11 = -yn / d
    s21 = 2.0 / d
    r0 = torch.stack([s11, s21], dim=-1)
    r1 = torch.stack([s21, s11], dim=-1)
    return torch.stack([r0, r1], dim=-2).to(torch.complex64)


def cascade(s, p):
    """Two line/open-stub sections per mask. p: [pair,16] in mm."""
    if p.shape != (len(s) // 2, 16) or len(s) % 2:
        raise ValueError("Mismatched TL/mask count")
    f = torch.as_tensor(F, device=p.device)
    w, l, ws, ls = p.reshape(-1, 4).unbind(1)
    blocks = cascade_2port_s(mlin_s2x2_torch(w, l, f), mloc_shunt_s2x2_torch(ws, ls, f))
    core = s6_to_s2x2_complex(s)
    return s2x2_to_s6_real(
        cascade_2port_s(cascade_2port_s(blocks[::2], core), blocks[1::2])
    ).float()


def tune(model, s, steps=160):
    # Differentiable 11-frequency equations adapted from step16 eval_diff.
    from optimize_ga import build_freq_interp_weights
    from pixelpa_v12_active import build_v4_phys_features_torch
    from real_bias_cascade import (
        apply_real_bias_to_imn_s6,
        apply_real_bias_to_omn_s6,
        real_drain_bias_block_s,
        real_gate_bias_block_s,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    b = len(s) // 2
    import copy

    v4_models = [copy.deepcopy(m).to(device).requires_grad_(False).eval() for m in model.active]
    F11_GHZ = np.linspace(2.2, 2.7, 11)
    freq_hz = F
    freqs_t = torch.as_tensor(F, device=device)
    s = s.to(device)
    f1 = F11_GHZ * 1e9
    f2 = 2.0 * f1
    f3 = 3.0 * f1
    w_int = []
    for fa in (f1, f2, f3):
        lo, hi, a = build_freq_interp_weights(freq_hz, fa)
        w_int.append(
            (
                torch.tensor(lo, dtype=torch.long, device=device),
                torch.tensor(hi, dtype=torch.long, device=device),
                torch.tensor(a, dtype=torch.float32, device=device).view(1, -1, 1),
            )
        )
    s_gb = real_gate_bias_block_s(freqs_t)
    s_db = real_drain_bias_block_s(freqs_t)
    fg_t = torch.tensor(F11_GHZ, dtype=torch.float32, device=device).unsqueeze(0).expand(b, 11)
    lo, hi = [torch.tensor(v, device=device) for v in (LOW, HIGH)]
    u = torch.full((b, 16), -0.5, device=device)
    u[:, 1::2] = -2.2
    opt = torch.optim.Adam([u.requires_grad_()], lr=0.08)
    best = torch.full((b,), torch.inf, device=device)
    result = torch.zeros_like(u)
    for _ in range(steps):
        opt.zero_grad()
        p = lo + (hi - lo) * u.sigmoid()
        a = cascade(s, p)
        si_h, so_h = a[::2], a[1::2]
        si = apply_real_bias_to_imn_s6(si_h, s_gb)
        so = apply_real_bias_to_omn_s6(so_h, s_db)

        def ip(s, w):
            return (1.0 - w[2]) * s[:, w[0], :] + w[2] * s[:, w[1], :]

        si1, si2 = ip(si, w_int[0]), ip(si, w_int[1])
        so1, so2, so3 = ip(so, w_int[0]), ip(so, w_int[1]), ip(so, w_int[2])
        gs1r, gs1i, gs2r, gs2i = si1[..., 4], si1[..., 5], si2[..., 4], si2[..., 5]
        gl1r, gl1i, gl2r, gl2i, gl3r, gl3i = (
            so1[..., 0],
            so1[..., 1],
            so2[..., 0],
            so2[..., 1],
            so3[..., 0],
            so3[..., 1],
        )
        gav = torch.clamp(
            (si1[..., 2] ** 2 + si1[..., 3] ** 2) / torch.clamp(1.0 - gs1r**2 - gs1i**2, min=1e-3),
            1e-3,
            1.0,
        )
        eta = torch.clamp(
            (so1[..., 2] ** 2 + so1[..., 3] ** 2) / torch.clamp(1.0 - gl1r**2 - gl1i**2, min=1e-3),
            1e-3,
            1.0,
        )
        pav_g = 29.0 + 10.0 * torch.log10(gav)
        feats = build_v4_phys_features_torch(
            fg_t, pav_g, gs1r, gs1i, gs2r, gs2i, gl1r, gl1i, gl2r, gl2i, gl3r, gl3i
        ).reshape(-1, 32)
        pr = torch.stack([m(feats) for m in v4_models], dim=0).mean(dim=0).view(b, 11, 7)
        pout_w = torch.pow(10.0, (pr[..., 0] - 30.0) / 10.0) * eta
        pout_dbm = 10.0 * torch.log10(torch.clamp(pout_w, min=1e-9)) + 30.0
        pav_w = 10.0 ** ((29.0 - 30.0) / 10.0)
        pae = 100.0 * (pout_w - pav_w) / torch.clamp(pr[..., 1], min=0.3)
        100.0 * pout_w / torch.clamp(pr[..., 1], min=0.3)
        gin = torch.complex(pr[..., 3], pr[..., 4])
        s11i = torch.complex(si1[..., 0], si1[..., 1])
        s21i = torch.complex(si1[..., 2], si1[..., 3])
        s22i = torch.complex(si1[..., 4], si1[..., 5])
        gin_pa = s11i + (s21i * s21i * gin) / (1.0 - s22i * gin + 1e-5)
        s11_db = 20.0 * torch.log10(torch.clamp(torch.abs(gin_pa), min=1e-5, max=0.999))
        avg = pae.mean(1)
        mn = pae.amin(1)
        po = pout_dbm.amin(1)
        worst = s11_db.amax(1)
        loss = (
            -avg
            - 0.55 * mn
            + 3 * torch.relu(57 - mn)
            + 13 * torch.relu(39.5 - po)
            + 8 * torch.relu(worst + 10.5)
        )
        with torch.no_grad():
            result = torch.where((loss < best)[:, None], p, result)
            best = torch.minimum(best, loss)
        loss.sum().backward()
        opt.step()
    if not torch.isfinite(best).all():
        raise ValueError("Non-finite tuning")
    return result.detach().cpu().numpy().round(3)


def estimate(model, px, tl):
    members = spectrum(model.members, px)
    p = torch.as_tensor(tl, dtype=torch.float32)
    if p.shape != (len(px) // 2, 16):
        raise ValueError("Expected one 16-value TL row per pair")
    if (
        not torch.isfinite(p).all()
        or (p < torch.tensor(LOW)).any()
        or (p > torch.tensor(HIGH)).any()
    ):
        raise ValueError("TL outside optimizer domain")
    raw = model.pa(cascade(members.mean(0), p))
    spread = np.stack([metrics(model.pa(cascade(v, p))) for v in members]).std(0)
    return raw, spread
