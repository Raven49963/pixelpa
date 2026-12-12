from typing import Any

import numpy as np

from .geometry_validation import _d2_variants


def _d2_nn_hamming(masks: np.ndarray, ref_masks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact D2-invariant 1-NN and 5-NN Hamming distances from `masks` to `ref_masks`."""
    ref_flat = (ref_masks > 0).astype(np.int16).reshape(len(ref_masks), 64)
    d1 = np.empty(len(masks), dtype=np.float32)
    d5 = np.empty(len(masks), dtype=np.float32)
    for i, m in enumerate(masks):
        v4 = _d2_variants(m > 0).astype(np.int16).reshape(4, 64)
        # (4, N_ref) Hamming via XOR = |a - b|
        dists = np.abs(v4[:, None, :] - ref_flat[None, :, :]).sum(axis=2).min(axis=0)
        s = np.partition(dists, 4)[:5]
        d1[i] = float(s.min())
        d5[i] = float(s.mean())
    return d1, d5


def _spectral_resonance_features(s6: np.ndarray, freq_hz: np.ndarray) -> dict[str, np.ndarray]:
    """Compute slope, curvature, group delay, min |S21| dB, and notch distance to 2.70 GHz in [2.0, 4.0] GHz."""
    f_ghz = freq_hz / 1e9
    m_edge = (f_ghz >= 2.0) & (f_ghz <= 4.0)
    idx = np.where(m_edge)[0]
    f_sub = f_ghz[idx]
    df = np.maximum(np.diff(f_sub), 1e-4)[None, :, None]

    sub = s6[:, idx, :]  # (N, F_sub, 6)
    d1 = np.diff(sub, axis=1) / df
    d2 = np.diff(d1, axis=1) / (0.5 * (df[:, 1:, :] + df[:, :-1, :]))
    slope_max = np.sqrt(np.sum(d1**2, axis=2)).max(axis=1)
    curv_max = np.sqrt(np.sum(d2**2, axis=2)).max(axis=1)

    s21_c = sub[:, :, 2] + 1j * sub[:, :, 3]
    s21_mag = np.maximum(np.abs(s21_c), 1e-5)
    s21_db = 20.0 * np.log10(s21_mag)
    min_s21_idx = np.argmin(s21_db, axis=1)
    min_s21_db = s21_db[np.arange(len(s21_db)), min_s21_idx]
    notch_f_ghz = f_sub[min_s21_idx]
    notch_dist_2p7 = np.abs(notch_f_ghz - 2.70)

    # S21 at ~2.70 GHz (closest bin) & group delay tau_g = -d(angle)/d(2*pi*f)
    i27 = int(np.argmin(np.abs(f_sub - 2.70)))
    s21_at_2p7_db = s21_db[:, i27]
    ph = np.unwrap(np.angle(s21_c), axis=1)
    gd_ns = np.abs(np.diff(ph, axis=1) / (2.0 * np.pi * np.diff(f_sub)[None, :]))
    gd_max = gd_ns.max(axis=1)

    return {
        "slope_max": slope_max.astype(np.float32),
        "curv_max": curv_max.astype(np.float32),
        "gd_max": gd_max.astype(np.float32),
        "min_s21_db": min_s21_db.astype(np.float32),
        "s21_2p7_db": s21_at_2p7_db.astype(np.float32),
        "notch_dist_2p7": notch_dist_2p7.astype(np.float32),
    }


def apply_v14_three_zone_gating(
    pred_avg_pae: np.ndarray,
    pred_min_pae: np.ndarray,
    pred_min_pout: np.ndarray,
    pred_max_s11: np.ndarray,
    q_avg: np.ndarray,
    q_min: np.ndarray,
    q_pout: np.ndarray,
    q_s11: np.ndarray,
    risk_score: np.ndarray,
    risk_flag_thr: float,
    ood_high: np.ndarray,
    s11_spec_db: float = -7.0,
) -> dict[str, Any]:
    """
    V14 P3.3 Three-Zone Decision Rule:
      - High risk OR OOD==HIGH ALWAYS forces SEND_HB (never AUTO_PASS, never SAFE_REJECT!).
      - Conservative lower/upper bounds decide AUTO_PASS vs SEND_HB vs SAFE_REJECT.
      - Outputs `shadow_decision` alongside operational flags for continuous monitoring.
    """
    high_risk = (risk_score >= risk_flag_thr) | ood_high

    avg_lcb = pred_avg_pae - q_avg
    min_lcb = pred_min_pae - q_min
    po_lcb = pred_min_pout - q_pout
    s11_ucb = pred_max_s11 + q_s11

    avg_ucb = pred_avg_pae + q_avg
    min_ucb = pred_min_pae + q_min
    po_ucb = pred_min_pout + q_pout
    s11_lcb = pred_max_s11 - q_s11

    auto_pass = (
        (~high_risk)
        & (avg_lcb >= 58.0)
        & (min_lcb >= 50.0)
        & (po_lcb >= 38.5)
        & (s11_ucb <= s11_spec_db)
    )
    safe_reject = (~high_risk) & (
        (avg_ucb < 58.0) | (min_ucb < 50.0) | (po_ucb < 38.5) | (s11_lcb > s11_spec_db)
    )
    send_hb = ~(auto_pass | safe_reject)

    shadow_decision = np.where(
        auto_pass, "AUTO_PASS", np.where(safe_reject, "SAFE_REJECT", "SEND_HB")
    )
    return {
        "auto_pass": auto_pass,
        "safe_reject": safe_reject,
        "send_hb": send_hb,
        "high_risk": high_risk,
        "min_pae_lcb": min_lcb,
        "s11_ucb": s11_ucb,
        "shadow_decision": shadow_decision.tolist(),
    }
