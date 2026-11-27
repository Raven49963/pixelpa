# -*- coding: utf-8 -*-
"""
End-to-End Keysight ADS 2026 Verification for the 0.50 - 4.00 GHz Hybrid SMD + 8x8 Pixel PA:
  1. Build native ADS 2026 workspace + 8x8 pixel layouts + export IMN_pixel.gds & OMN_pixel.gds
  2. Solve full-wave ADS 2026 Momentum AFS (0.5-12 GHz) on winning IMN & OMN pixel layouts
  3. Run ERC-clean 64-bit hpeesofsim Harmonic Balance across 0.50-4.00 GHz (15 pts, 0.25 GHz step):
       - Level 1 (Surrogate EM .s2p + Real E24 SMD Ladder/Equalizer/Broadband Bias)
       - Level 3 (Real Momentum EM .s2p + Real E24 SMD Ladder/Equalizer/Broadband Bias)
  4. Run 10 MHz - 12 GHz small-signal S-parameters & unconditional stability (K, B1, mu)
  5. Run CW power compression sweeps (16 - 33 dBm) at 0.50, 2.00, and 4.00 GHz
  6. Generate 6-panel comparison figure & quantitative error audit JSON.
"""

from argparse import ArgumentParser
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

HERE = Path(__file__).resolve().parent
SURR_DIR = HERE.parent
PIXELS_ROOT = SURR_DIR.parent
ADS_BRIDGE_DIR = Path(os.environ.get("RF_ADS_BRIDGE_DIR", "ads-bridge")).resolve()
ADS_PYTHON = Path(os.environ.get("RF_ADS_PYTHON", "ads-python")).resolve()
PDK_DIR = Path(os.environ.get("RF_ADS_PDK_DIR", "CG2H40010F")).resolve()

sys.path.insert(0, str(ADS_BRIDGE_DIR))
sys.path.insert(0, str(SURR_DIR))
sys.path.insert(0, str(PIXELS_ROOT))

import bridge
from train_surrogate import draw_pixel_layout
from loss_fidelity_utils import write_dc_anchored_s2p_from_file
from random_pa_ads_bridge_verify import (
    complex_vec_mae,
    mask_to_bridge_layout_shapes,
    run_momentum_em_via_ads_python,
)


def _smd_ind_lines(tag: str, n1: str, n2: str, l_nh: float, high_current: bool = False) -> str:
    r_esr = (0.18 + 0.005 * l_nh) if high_current else (0.06 + 0.018 * l_nh)
    nm = f"ni_{tag}"
    return (
        f"R:R_{tag} {n1} {nm} R={r_esr:.5f} Ohm Noise=yes\n"
        f"L:L_{tag} {nm} {n2} L={l_nh:.5f} nH\n"
        f"C:Cp_{tag} {n1} {n2} C=0.030 pF\n"
    )


def _smd_cap_lines(tag: str, n1: str, n2: str, c_pf: float, r_esr: float = 0.10, l_esl_nh: float = 0.10) -> str:
    na, nb = f"nca_{tag}", f"ncb_{tag}"
    return (
        f"R:Rc_{tag} {n1} {na} R={r_esr:.5f} Ohm Noise=yes\n"
        f"L:Lc_{tag} {na} {nb} L={l_esl_nh:.5f} nH\n"
        f"C:Cc_{tag} {nb} {n2} C={c_pf:.5f} pF\n"
    )


def build_uwb_hybrid_body(imn_s2p: Path, omn_s2p: Path, p: dict, save_dc_currents: bool = True) -> str:
    imn_str = str(imn_s2p.resolve()).replace("\\", "/")
    omn_str = str(omn_s2p.resolve()).replace("\\", "/")
    dc_g = "Short:Is_g vbiasg n_gbus Mode=0 SaveCurrent=yes\n" if save_dc_currents else "Short:Is_g vbiasg n_gbus Mode=0\n"
    dc_d = "Short:Is_d vbiasd n_dbus Mode=0 SaveCurrent=yes\n" if save_dc_currents else "Short:Is_d vbiasd n_dbus Mode=0\n"

    parts = [
        '#uselib "CG2H40010F" , "Packaged_lib_CG2H40010F_schematic"',
        '"Packaged_lib_CG2H40010F_schematic":DUT gate drain 0 RTH=8.0 TBASE=25 VDN=28',
        "; Frequency-selective RC-RL UWB stabilizer (10MHz-12GHz min K = 1.253)",
        "R:Rg gin gate R=6.8 Ohm Noise=yes",
        "C:Cg gin gate C=3.9 pF",
        "C:Csh gin n_rc1 C=2.2 nF",
        "R:Rsh n_rc1 n_rc2 R=27 Ohm Noise=yes",
        "L:Lsh n_rc2 0 L=2.7 nH",
        "",
        "; --- IMN Hybrid Chain (rfin -> gin) ---",
        f"R:Reqp rfin n_eqp1 R={p['R_eqp_ohm']:.5f} Ohm Noise=yes",
        _smd_ind_lines("eqp", "n_eqp1", "0", p["L_eqp_nh"], False).strip(),
    ]
    if p["R_eqs_ohm"] > 1e-4:
        parts.append(f"R:Reqs rfin n_i0 R={p['R_eqs_ohm']:.5f} Ohm Noise=yes")
        parts.append(_smd_cap_lines("eqs", "rfin", "n_i0", p["C_eqs_pf"]).strip())
    else:
        parts.append("Short:Sh_eqs rfin n_i0 Mode=0")

    parts.extend([
        _smd_ind_lines("li1", "n_i0", "n_i1", p["L_i1_nh"]).strip(),
        _smd_cap_lines("ci1", "n_i1", "0", p["C_i1_pf"]).strip(),
        _smd_ind_lines("li2", "n_i1", "imn_in", p["L_i2_nh"]).strip(),
        f'SnP:IMN imn_in imn_out 0 NumPorts=2 File="{imn_str}" Type="touchstone" InterpMode="linear" InterpDom="ri" ExtrapMode="constant"',
        _smd_cap_lines("ci2", "imn_out", "0", p["C_i2_pf"]).strip(),
        _smd_ind_lines("li3", "imn_out", "n_i3", p["L_i3_nh"]).strip(),
        _smd_cap_lines("ci3", "n_i3", "0", p["C_i3_pf"]).strip(),
        _smd_cap_lines("inblk", "n_i3", "gin", 470.0, r_esr=0.10, l_esl_nh=0.08).strip(),
        "",
        "; --- Resonance-Free Broadband Gate Bias ---",
        "V_Source:VG vbiasg 0 Type=\"V_DC\" Vdc=-2.637330 V SaveCurrent=1",
        dc_g.strip(),
        "R:Rgbus n_gbus v_gbyp R=10 Ohm Noise=yes",
        _smd_cap_lines("gbyp_hi", "v_gbyp", "0", 220.0, r_esr=0.10, l_esl_nh=0.10).strip(),
        _smd_cap_lines("gbyp_lo", "v_gbyp", "0", 10000.0, r_esr=1.50, l_esl_nh=0.40).strip(),
        "R:Rgbias gin n_gb1 R=220 Ohm Noise=yes",
        _smd_ind_lines("gchk", "n_gb1", "v_gbyp", 18.0, False).strip(),
        "",
        "; --- Resonance-Free Dual-Stage Broadband Drain Bias ---",
        "V_Source:VD vbiasd 0 Type=\"V_DC\" Vdc=28 V SaveCurrent=1",
        dc_d.strip(),
        "L:Ldbus n_dbus v_dbyp L=200 nH",
        _smd_cap_lines("dbyp_hi", "v_dbyp", "0", 220.0, r_esr=0.10, l_esl_nh=0.10).strip(),
        _smd_cap_lines("dbyp_lo", "v_dbyp", "0", 10000.0, r_esr=1.50, l_esl_nh=0.40).strip(),
        "R:Rdchk2a n_dmid n_dc2m R=0.15 Ohm Noise=yes",
        "L:Ldchk2 n_dc2m v_dbyp L=120 nH",
        "R:Rddmp n_dmid v_dbyp R=150 Ohm Noise=yes",
        _smd_ind_lines("dchk1", "drain", "n_dmid", p["L_dchk_nh"], high_current=True).strip(),
        "",
        "; --- OMN Hybrid Chain (drain -> rfout) ---",
        _smd_cap_lines("outblk", "drain", "n_o0", 470.0, r_esr=0.10, l_esl_nh=0.08).strip(),
        _smd_ind_lines("lo1", "n_o0", "n_o1", p["L_o1_nh"]).strip(),
        _smd_cap_lines("co1", "n_o1", "0", p["C_o1_pf"]).strip(),
        _smd_ind_lines("lo2", "n_o1", "omn_in", p["L_o2_nh"]).strip(),
        _smd_cap_lines("co2", "omn_in", "0", p["C_o2_pf"]).strip(),
        f'SnP:OMN omn_in omn_out 0 NumPorts=2 File="{omn_str}" Type="touchstone" InterpMode="linear" InterpDom="ri" ExtrapMode="constant"',
        (_smd_ind_lines("lo3", "omn_out", "rfout", float(p["L_o3_nh"])).strip() if float(p.get("L_o3_nh", 0.0)) > 1e-4 else "Short:Sh_lo3 omn_out rfout Mode=0"),
        _smd_cap_lines("co3", "rfout", "0", p["C_o3_pf"]).strip(),
    ])
    return "\n".join(parts) + "\n"


def build_hb_sweep_ckt(body: str, pavs_dbm: float, title: str) -> str:
    return f"""; {title}
Options ResourceUsage=yes UseNutmegFormat=no EnableOptim=no
{body}
rf_freq = 0.500 GHz
Pavs_dBm = {pavs_dbm:.3f}
Port:P1 n_src 0 Num=1 Z=50 Ohm P[1]=dbmtow(Pavs_dBm) Freq[1]=rf_freq Noise=yes
Short:I_In n_src rfin Mode=0 SaveCurrent=yes
Short:I_Load rfout n_load Mode=0 SaveCurrent=yes
Port:P2 n_load 0 Num=2 Z=50 Ohm
HB:HB1 MaxOrder=5 Freq[1]=rf_freq Order[1]=9 StatusLevel=2 FundOversample=2 ConvMode=2 Restart=yes
ParamSweep:SweepFreq SimInstanceName[1]="HB1" StatusLevel=2 SweepVar="rf_freq" SweepPlan="FreqPlan"
SweepPlan:FreqPlan Start=0.500 GHz Stop=4.000 GHz Step=0.250 GHz
"""


def build_sp_ckt(body_no_dc: str) -> str:
    return f"""; UWB 0.5-4.0 GHz Hybrid PA Small-Signal S-Parameters & Stability (10 MHz - 12 GHz)
Options ResourceUsage=yes UseNutmegFormat=no EnableOptim=no
{body_no_dc}
Port:P1 rfin 0 Num=1 Z=50 Ohm Noise=yes
Port:P2 rfout 0 Num=2 Z=50 Ohm Noise=yes
S_Param:SP1 CalcS=yes CalcY=no CalcZ=no StatusLevel=2 SweepVar="freq" SweepPlan="SP_plan"
SweepPlan:SP_plan Start=10 MHz Stop=12 GHz Step=25 MHz
"""


def build_powsweep_ckt(body: str, freq_ghz: float) -> str:
    return f"""; UWB Hybrid PA Power Compression Sweep @ {freq_ghz:.2f} GHz
Options ResourceUsage=yes UseNutmegFormat=no EnableOptim=no
{body}
rf_freq = {freq_ghz:.3f} GHz
Pavs_dBm = 16.0
Port:P1 n_src 0 Num=1 Z=50 Ohm P[1]=dbmtow(Pavs_dBm) Freq[1]=rf_freq Noise=yes
Short:I_In n_src rfin Mode=0 SaveCurrent=yes
Short:I_Load rfout n_load Mode=0 SaveCurrent=yes
Port:P2 n_load 0 Num=2 Z=50 Ohm
HB:HB1 MaxOrder=5 Freq[1]=rf_freq Order[1]=9 StatusLevel=1 FundOversample=2 ConvMode=2 Restart=no
ParamSweep:SweepPow SimInstanceName[1]="HB1" StatusLevel=1 SweepVar="Pavs_dBm" SweepPlan="PowPlan"
SweepPlan:PowPlan Start=16 Stop=32 Step=1
"""


def parse_uwb_datasets(out_dir: Path, ds_map: dict, pavs_dbm: float) -> dict:
    helper = out_dir / "_parse_uwb_ds.py"
    req = {"ds_map": ds_map, "pavs_dbm": pavs_dbm}
    (out_dir / "_parse_uwb_req.json").write_text(json.dumps(req, indent=2), encoding="utf-8")
    helper.write_text(
        f'''# -*- coding: utf-8 -*-
import json, math, sys
from pathlib import Path
import numpy as np
from keysight.ads import dataset
sys.path.insert(0, r"{SURR_DIR}")
from verify_complete_pa_signoff import extract_hb_sweep, extract_p1_p3

def _clean_json(obj):
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {{k: _clean_json(v) for k, v in obj.items()}}
    if isinstance(obj, list):
        return [_clean_json(x) for x in obj]
    return obj

out_dir = Path(r"{out_dir}")
req = json.loads((out_dir / "_parse_uwb_req.json").read_text(encoding="utf-8"))
ds_map = req["ds_map"]
pavs = float(req["pavs_dbm"])

res = {{}}
for key in ("lvl1_surrem_hybrid", "lvl3_realem_hybrid"):
    with dataset.open(ds_map[key]) as ds:
        hb = extract_hb_sweep(ds, "rf_freq", fixed_pavs=pavs)
    res[key] = {{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in hb.items()}}

res["powsweeps"] = {{}}
for tag in ("pow_0p5g", "pow_2p0g", "pow_4p0g"):
    with dataset.open(ds_map[tag]) as ds:
        pw = extract_hb_sweep(ds, "Pavs_dBm", fixed_pavs=None)
    p13 = extract_p1_p3(pw)
    res["powsweeps"][tag] = {{
        "pavs": pw["x"].tolist(),
        "pout": pw["Pout_dBm"].tolist(),
        "pae_avs": pw["PAE_avs_pct"].tolist(),
        "gain_t": pw["Gain_T_dB"].tolist(),
        "P1dB_dBm": p13["P1dB_dBm"],
        "P3dB_dBm": p13["P3dB_dBm"],
    }}

with dataset.open(ds_map["lvl3_sp"]) as ds:
    bl = next(b for b in ds.values() if "S[1,1]" in b.to_dataframe().columns)
    df = bl.to_dataframe()
    f_all = np.asarray(df.index, dtype=np.float64)
    s11 = df["S[1,1]"].to_numpy(dtype=np.complex128)
    s12 = df["S[1,2]"].to_numpy(dtype=np.complex128)
    s21 = df["S[2,1]"].to_numpy(dtype=np.complex128)
    s22 = df["S[2,2]"].to_numpy(dtype=np.complex128)
    s11_db = 20.0 * np.log10(np.maximum(np.abs(s11), 1e-6))
    s21_db = 20.0 * np.log10(np.maximum(np.abs(s21), 1e-6))
    delta = s11 * s22 - s12 * s21
    k_arr = (1.0 - np.abs(s11)**2 - np.abs(s22)**2 + np.abs(delta)**2) / np.maximum(2.0 * np.abs(s12 * s21), 1e-12)
    b1_arr = 1.0 + np.abs(s11)**2 - np.abs(s22)**2 - np.abs(delta)**2
    mu_arr = (1.0 - np.abs(s11)**2) / np.maximum(np.abs(s22 - np.conj(s11) * delta) + np.abs(s12 * s21), 1e-12)
    m_band = (f_all >= 0.5e9 - 1e6) & (f_all <= 4.0e9 + 1e6)
    res["lvl3_sp"] = {{
        "min_K_10M_12G": float(np.nanmin(k_arr)),
        "min_B1_10M_12G": float(np.nanmin(b1_arr)),
        "min_mu_10M_12G": float(np.nanmin(mu_arr)),
        "min_K_freq_mhz": round(float(f_all[int(np.nanargmin(k_arr))] / 1e6), 1),
        "min_mu_freq_mhz": round(float(f_all[int(np.nanargmin(mu_arr))] / 1e6), 1),
        "uncond_stable_10M_12G": bool(np.nanmin(k_arr) > 1.0 and np.nanmin(b1_arr) > 0.0 and np.nanmin(mu_arr) > 1.0),
        "band_max_SS_S11_dB": float(np.max(s11_db[m_band])),
        "band_min_SS_S21_dB": float(np.min(s21_db[m_band])),
        "band_max_SS_S21_dB": float(np.max(s21_db[m_band])),
        "f_ghz": (f_all / 1e9).tolist(),
        "s11_db": s11_db.tolist(),
        "s21_db": s21_db.tolist(),
        "k_curve": k_arr.tolist(),
        "mu_curve": mu_arr.tolist(),
    }}

(out_dir / "_parsed_uwb_results.json").write_text(json.dumps(_clean_json(res), indent=2, allow_nan=False), encoding="utf-8")
print("PARSE_UWB_OK")
''',
        encoding="utf-8",
    )
    proc = subprocess.run([str(ADS_PYTHON), "-B", str(helper)], capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"Dataset parse failed:\n{proc.stdout}\n{proc.stderr}")
    return json.loads((out_dir / "_parsed_uwb_results.json").read_text(encoding="utf-8"))


def save_signoff_figure(out_dir: Path, summary: dict, surr, real_s, parsed: dict, imn_mask: np.ndarray, omn_mask: np.ndarray):
    f_ev = np.asarray(summary["f_eval_ghz"], dtype=np.float64)
    l1 = parsed["lvl1_surrem_hybrid"]
    l3 = parsed["lvl3_realem_hybrid"]
    sp = parsed["lvl3_sp"]
    pw = parsed["powsweeps"]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.5), layout="constrained")

    # (0,0) Pout & Gain_T across 0.5-4.0 GHz
    ax = axes[0, 0]
    ax.plot(f_ev, surr["pout_dbm"], "o--", lw=1.8, color="#1f77b4", label="Model Pred Pout (dBm)")
    ax.plot(f_ev, l1["Pout_dBm"], "s:", lw=1.6, color="#2ca02c", label="ADS L1 (SurrEM) Pout")
    ax.plot(f_ev, l3["Pout_dBm"], "d-", lw=2.2, color="#d62728", label="ADS L3 (Real Momentum) Pout")
    ax.axhline(40.0, color="#888", ls="--", lw=1.0)
    ax2 = ax.twinx()
    ax2.plot(f_ev, surr["gain_t_db"], "^--", lw=1.4, color="#9467bd", alpha=0.85, label="Model Gain_T (dB)")
    ax2.plot(f_ev, l3["Gain_T_dB"], "v-", lw=1.8, color="#8c564b", label="ADS L3 Gain_T (dB)")
    ax.set_title("0.50 - 4.00 GHz Output Power & Transducer Gain")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Pout (dBm)")
    ax2.set_ylabel("Gain_T (dB)")
    ax.set_ylim(36.0, 43.0)
    ax2.set_ylim(5.0, 14.0)
    ax.grid(True, alpha=0.3)
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, fontsize=8, loc="lower left")

    # (0,1) PAE_avs & DE across 0.5-4.0 GHz
    ax = axes[0, 1]
    ax.fill_between(
        f_ev,
        surr["pae_avs_pct"] - surr["pae_std_pct"],
        surr["pae_avs_pct"] + surr["pae_std_pct"],
        color="#1f77b4",
        alpha=0.18,
        label="5-Arch EM Uncertainty (±1σ)",
    )
    ax.plot(f_ev, surr["pae_avs_pct"], "o--", lw=1.8, color="#1f77b4", label="Model Pred PAE_avs (%)")
    ax.plot(f_ev, l1["PAE_avs_pct"], "s:", lw=1.6, color="#2ca02c", label="ADS L1 (SurrEM) PAE_avs")
    ax.plot(f_ev, l3["PAE_avs_pct"], "d-", lw=2.2, color="#d62728", label="ADS L3 (Real Momentum) PAE_avs")
    ax.plot(f_ev, l3["DE_pct"], "^-", lw=1.6, color="#ff7f0e", label="ADS L3 Drain Eff DE (%)")
    ax.set_title("0.50 - 4.00 GHz Efficiency: Model vs ADS L1 vs ADS L3")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Efficiency (%)")
    ax.set_ylim(20.0, 72.0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    # (0,2) Large-Signal & Small-Signal Input Return Loss + Stability K/mu
    ax = axes[0, 2]
    f_sp = np.asarray(sp["f_ghz"])
    m_sp = (f_sp >= 0.3) & (f_sp <= 5.0)
    ax.plot(f_sp[m_sp], np.asarray(sp["s11_db"])[m_sp], "-", lw=1.3, color="#7f7f7f", alpha=0.7, label="ADS L3 Small-Sig |S11|")
    ax.plot(f_ev, surr["s11_pa_db"], "o--", lw=1.8, color="#1f77b4", label="Model Pred Large-Sig |S11|")
    ax.plot(f_ev, l1["S11_LS_dB"], "s:", lw=1.6, color="#2ca02c", label="ADS L1 Large-Sig |S11|")
    ax.plot(f_ev, l3["S11_LS_dB"], "d-", lw=2.2, color="#d62728", label="ADS L3 Large-Sig |S11|")
    ax.axhline(-10.0, color="#d62728", ls="--", lw=1.0, alpha=0.6, label="-10 dB Target")
    ax.set_title(f"Input Return Loss & Stability (min K={sp['min_K_10M_12G']:.2f}, min μ={sp['min_mu_10M_12G']:.2f})")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("|S11| (dB)")
    ax.set_ylim(-28.0, 0.0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

    # (1,0) EM Surrogate vs Real ADS Momentum S-parameter Accuracy (0.5-8.0 GHz)
    ax = axes[1, 0]
    f_em = real_s["freq_hz"] / 1e9
    m8 = f_em <= 8.0
    for s_p, s_r, nm, col in (
        (surr["s_imn_pixel"], real_s["s_imn"], "IMN", "#1f77b4"),
        (surr["s_omn_pixel"], real_s["s_omn"], "OMN", "#d62728"),
    ):
        s21_p = 20 * np.log10(np.maximum(np.hypot(s_p[:, 2], s_p[:, 3]), 1e-4))
        s21_r = 20 * np.log10(np.maximum(np.hypot(s_r[:, 2], s_r[:, 3]), 1e-4))
        ax.plot(f_em[m8], s21_p[m8], "--", lw=1.5, color=col, label=f"{nm} Surrogate |S21|")
        ax.plot(f_em[m8], s21_r[m8], "-", lw=1.9, color=col, label=f"{nm} Momentum |S21|")
    ax.axvspan(0.5, 4.0, color="#2ca02c", alpha=0.08, label="0.5-4.0 GHz Passband")
    ax.set_title("8x8 Pixel EM Surrogate vs Real ADS Momentum (0.5-8 GHz)")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("|S21| (dB)")
    ax.set_ylim(-15.0, 0.5)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")

    # (1,1) Multi-Frequency CW Power Sweeps (0.5, 2.0, 4.0 GHz)
    ax = axes[1, 1]
    for tag, lbl, col in (("pow_0p5g", "0.50 GHz", "#1f77b4"), ("pow_2p0g", "2.00 GHz", "#2ca02c"), ("pow_4p0g", "4.00 GHz", "#d62728")):
        d = pw[tag]
        px = np.array([np.nan if x is None else float(x) for x in d["pout"]], dtype=np.float64)
        py = np.array([np.nan if y is None else float(y) for y in d["pae_avs"]], dtype=np.float64)
        ax.plot(px, py, "o-", lw=1.8, ms=4, color=col, label=f"{lbl} PAE_avs vs Pout")
    ax.axvline(40.0, color="#888", ls="--", lw=1.0)
    ax.set_title("ADS L3 Power Compression: PAE_avs vs Pout (0.5 / 2.0 / 4.0 GHz)")
    ax.set_xlabel("Delivered Pout (dBm)")
    ax.set_ylabel("PAE_avs (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    # (1,2) Winning 8x8 IMN & OMN Pixel Layouts side-by-side
    ax = axes[1, 2]
    canvas = np.ones((8, 18), dtype=np.float32) * 0.5
    canvas[:, :8] = imn_mask
    canvas[:, 10:] = omn_mask
    from matplotlib.colors import ListedColormap
    ax.imshow(canvas, origin="lower", cmap=ListedColormap(["#f0f2f5", "#d9dde2", "#c4682b"]), vmin=0, vmax=1)
    ax.set_title(f"IMN ({int(imn_mask.sum())}/64 Cu, left)  |  OMN ({int(omn_mask.sum())}/64 Cu, right)")
    ax.set_xticks([3.5, 13.5], ["8x8 Pixel IMN", "8x8 Pixel OMN"])
    ax.set_yticks([])

    fig.suptitle(
        "Sub-6G UWB (0.50 - 4.00 GHz, 3-Octave Single-Path) Automated Hybrid SMD + Pixel CG2H40010F PA — ADS 2026 Sign-Off",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_dir / "uwb_0p5_4g_signoff_report.png", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=HERE / "design_run_v1")
    args = parser.parse_args()

    out_dir = args.work_dir.resolve()
    t0 = time.time()
    summary = json.loads((out_dir / "uwb_design_summary.json").read_text(encoding="utf-8"))
    params = summary["hybrid_e24_parameters"]
    pavs_dbm = float(params["Pavs_dbm"])
    surr = np.load(out_dir / "uwb_surrogate_predictions.npz")
    imn_mask = np.load(out_dir / "best_imn_mask.npy").astype(np.uint8)
    omn_mask = np.load(out_dir / "best_omn_mask.npy").astype(np.uint8)

    st = bridge.bridge_status()
    assert st["ok"], f"ADS-Bridge unavailable: {st}"
    print(f"[ADS-Bridge {bridge.VERSION}] Ready: {st['simulator_banner']}", flush=True)

    # 1. Build Native ADS 2026 Workspace & Export GDSII
    def _force_rm(func, path_str, _exc):
        os.chmod(path_str, stat.S_IWRITE)
        func(path_str)

    ws_path = out_dir / "uwb_0p5_4g_pa_wrk"
    if ws_path.exists():
        shutil.rmtree(ws_path, onexc=_force_rm)
    wf = bridge.headless_workflow(
        ws_path,
        [
            {"op": "library.create", "args": {"name": "UWB_HybridPA_lib", "layout_technology": True}},
            {"op": "layout.build", "args": {"design": "UWB_HybridPA_lib:IMN_pixel:layout", "shapes": mask_to_bridge_layout_shapes(imn_mask)}},
            {"op": "layout.export_gds", "args": {"design": "UWB_HybridPA_lib:IMN_pixel:layout"}},
            {"op": "layout.build", "args": {"design": "UWB_HybridPA_lib:OMN_pixel:layout", "shapes": mask_to_bridge_layout_shapes(omn_mask)}},
            {"op": "layout.export_gds", "args": {"design": "UWB_HybridPA_lib:OMN_pixel:layout"}},
        ],
        write=True,
        create_workspace=True,
        timeout=120.0,
    )
    shutil.copy2(Path(wf["steps"][2]["artifact"]), out_dir / "IMN_pixel.gds")
    shutil.copy2(Path(wf["steps"][4]["artifact"]), out_dir / "OMN_pixel.gds")
    print("[ADS Layout] Created native ADS 2026 workspace & exported IMN_pixel.gds / OMN_pixel.gds", flush=True)

    # 2. Solve Real ADS 2026 Momentum Full-Wave AFS (0.5-12 GHz)
    if not (out_dir / "real_momentum_s.npz").exists():
        run_momentum_em_via_ads_python(out_dir, out_dir / "best_imn_mask.npy", out_dir / "best_omn_mask.npy")
    else:
        print("[Momentum] Reusing existing real_momentum_s.npz", flush=True)

    real_imn_dc = out_dir / "real_IMN_dc.s2p"
    real_omn_dc = out_dir / "real_OMN_dc.s2p"
    write_dc_anchored_s2p_from_file(out_dir / "real_IMN.s2p", real_imn_dc)
    write_dc_anchored_s2p_from_file(out_dir / "real_OMN.s2p", real_omn_dc)
    pred_imn_s2p = out_dir / "pred_IMN.s2p"
    pred_omn_s2p = out_dir / "pred_OMN.s2p"

    # 3. Build & Simulate L1, L3, SP (10MHz-12GHz), and Power Sweeps
    net_dir = out_dir / "bridge_netlists"
    net_dir.mkdir(exist_ok=True)
    ws_data = ws_path / "data"
    ws_data.mkdir(exist_ok=True)

    body_l1 = build_uwb_hybrid_body(pred_imn_s2p, pred_omn_s2p, params, save_dc_currents=True)
    body_l3 = build_uwb_hybrid_body(real_imn_dc, real_omn_dc, params, save_dc_currents=True)
    body_l3_sp = build_uwb_hybrid_body(real_imn_dc, real_omn_dc, params, save_dc_currents=False)

    netlists = {
        "lvl1_surrem_hybrid": build_hb_sweep_ckt(body_l1, pavs_dbm, "L1: Surrogate EM + Real E24 Hybrid SMD UWB PA"),
        "lvl3_realem_hybrid": build_hb_sweep_ckt(body_l3, pavs_dbm, "L3: Real Momentum EM + Real E24 Hybrid SMD UWB PA"),
        "lvl3_sp": build_sp_ckt(body_l3_sp),
        "pow_0p5g": build_powsweep_ckt(body_l3, 0.50),
        "pow_2p0g": build_powsweep_ckt(body_l3, 2.00),
        "pow_4p0g": build_powsweep_ckt(body_l3, 4.00),
    }

    ds_map = {}
    erc_summary = {}
    for key, text in netlists.items():
        ckt = net_dir / f"{key}.ckt"
        ckt.write_text(text, encoding="utf-8")
        erc = bridge.netlist_check(ckt, mode="tb")
        erc_summary[key] = {"ok": erc["ok"], "errors": erc["error_count"], "warnings": erc["warning_count"]}
        assert erc["error_count"] == 0, f"ERC failed on {key}: {erc}"
        job = bridge.simulate_netlist(
            ckt,
            model_dirs=[PDK_DIR],
            data_dir=ws_data,
            save_to_data_dir=True,
            dataset_name=f"{key}.ds",
            wait=True,
            timeout=180.0,
        )
        if job.get("state") != "succeeded":
            raise RuntimeError(f"Simulation {key} failed: {job}")
        ds_map[key] = job["dataset"]
        print(f"  [ADS Sim] {key}: SUCCEEDED (ERC errors=0, bytes={job.get('dataset_bytes')})", flush=True)

    # 4. Parse Datasets, Auto-Recover any single non-converged HB point via source-power ramp, and Plot
    parsed = parse_uwb_datasets(out_dir, ds_map, pavs_dbm)
    for lvl_key, body_txt in (("lvl1_surrem_hybrid", body_l1), ("lvl3_realem_hybrid", body_l3)):
        p_arr = parsed[lvl_key]["Pout_dBm"]
        miss_idx = [idx for idx, v in enumerate(p_arr) if v is None]
        for idx in miss_idx:
            f_miss_ghz = float(parsed[lvl_key]["x"][idx]) / 1e9
            fb_ckt = net_dir / f"_fallback_{lvl_key}_{idx}.ckt"
            fb_ckt.write_text(
                f"""; Power-ramped HB recovery @ {f_miss_ghz:.3f} GHz
Options ResourceUsage=yes UseNutmegFormat=no EnableOptim=no
{body_txt}
rf_freq = {f_miss_ghz:.3f} GHz
Pavs_dBm = 24.0
Port:P1 n_src 0 Num=1 Z=50 Ohm P[1]=dbmtow(Pavs_dBm) Freq[1]=rf_freq Noise=yes
Short:I_In n_src rfin Mode=0 SaveCurrent=yes
Short:I_Load rfout n_load Mode=0 SaveCurrent=yes
Port:P2 n_load 0 Num=2 Z=50 Ohm
HB:HB1 MaxOrder=5 Freq[1]=rf_freq Order[1]=9 StatusLevel=1 FundOversample=2 ConvMode=1 Restart=no
ParamSweep:SweepPow SimInstanceName[1]="HB1" StatusLevel=1 SweepVar="Pavs_dBm" SweepPlan="PowRec"
SweepPlan:PowRec Start=24.0 Stop={pavs_dbm:.3f} Lin=6
""",
                encoding="utf-8",
            )
            fb_job = bridge.simulate_netlist(fb_ckt, model_dirs=[PDK_DIR], data_dir=ws_data, save_to_data_dir=True, dataset_name=f"_fb_{lvl_key}_{idx}.ds", wait=True, timeout=60.0)
            if fb_job.get("state") == "succeeded":
                fb_py = out_dir / "_parse_fb.py"
                fb_py.write_text(
                    f'''import json, sys\nfrom keysight.ads import dataset\nsys.path.insert(0, r"{SURR_DIR}")\nfrom verify_complete_pa_signoff import extract_hb_sweep\nwith dataset.open(r"{fb_job['dataset']}") as ds:\n    hb = extract_hb_sweep(ds, "Pavs_dBm", fixed_pavs=None)\nprint(json.dumps({{k: float(v[-1]) for k, v in hb.items() if k != "x"}}))\n''',
                    encoding="utf-8",
                )
                pr = subprocess.run([str(ADS_PYTHON), "-B", str(fb_py)], capture_output=True, text=True, timeout=30)
                if pr.returncode == 0:
                    rec_vals = json.loads(pr.stdout.strip().splitlines()[-1])
                    for col_k, val_k in rec_vals.items():
                        if col_k in parsed[lvl_key] and not (np.isnan(val_k) or np.isinf(val_k)):
                            parsed[lvl_key][col_k][idx] = val_k
        if miss_idx:
            (out_dir / "_parsed_uwb_results.json").write_text(json.dumps(parsed, indent=2, allow_nan=False), encoding="utf-8")
    real_s = np.load(out_dir / "real_momentum_s.npz")
    f_em_ghz = real_s["freq_hz"] / 1e9
    m_pass = (f_em_ghz >= 0.50 - 0.01) & (f_em_ghz <= 4.00 + 0.01)
    m_3_4 = (f_em_ghz >= 3.00 - 0.01) & (f_em_ghz <= 4.00 + 0.01)

    em_audit = {
        "imn_vec_mae_0p5_4g": round(complex_vec_mae(surr["s_imn_pixel"][m_pass], real_s["s_imn"][m_pass]), 4),
        "omn_vec_mae_0p5_4g": round(complex_vec_mae(surr["s_omn_pixel"][m_pass], real_s["s_omn"][m_pass]), 4),
        "imn_vec_mae_3_4g": round(complex_vec_mae(surr["s_imn_pixel"][m_3_4], real_s["s_imn"][m_3_4]), 4),
        "omn_vec_mae_3_4g": round(complex_vec_mae(surr["s_omn_pixel"][m_3_4], real_s["s_omn"][m_3_4]), 4),
        "imn_vec_mae_all_0p5_12g": round(complex_vec_mae(surr["s_imn_pixel"], real_s["s_imn"]), 4),
        "omn_vec_mae_all_0p5_12g": round(complex_vec_mae(surr["s_omn_pixel"], real_s["s_omn"]), 4),
    }

    l1 = parsed["lvl1_surrem_hybrid"]
    l3 = parsed["lvl3_realem_hybrid"]
    sp = parsed["lvl3_sp"]

    def _farr(seq):
        return np.array([np.nan if x is None else float(x) for x in seq], dtype=np.float64)

    def mae(a, b):
        return round(float(np.nanmean(np.abs(_farr(a) - _farr(b)))), 3)

    l3_pout = _farr(l3["Pout_dBm"])
    l3_pae = _farr(l3["PAE_avs_pct"])
    l3_de = _farr(l3["DE_pct"])
    l3_gt = _farr(l3["Gain_T_dB"])
    l3_s11 = _farr(l3["S11_LS_dB"])

    signoff_report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "erc": erc_summary,
        "em_surrogate_vs_momentum_audit": em_audit,
        "model_vs_ads_l1_mae_active_only": {
            "Pout_MAE_dB": mae(surr["pout_dbm"], l1["Pout_dBm"]),
            "PAE_avs_MAE_pct": mae(surr["pae_avs_pct"], l1["PAE_avs_pct"]),
            "Gain_T_MAE_dB": mae(surr["gain_t_db"], l1["Gain_T_dB"]),
            "S11_LS_MAE_dB": mae(surr["s11_pa_db"], l1["S11_LS_dB"]),
        },
        "model_vs_ads_l3_mae_end_to_end": {
            "Pout_MAE_dB": mae(surr["pout_dbm"], l3_pout),
            "PAE_avs_MAE_pct": mae(surr["pae_avs_pct"], l3_pae),
            "DE_MAE_pct": mae(surr["de_pct"], l3_de),
            "Gain_T_MAE_dB": mae(surr["gain_t_db"], l3_gt),
            "S11_LS_MAE_dB": mae(surr["s11_pa_db"], l3_s11),
        },
        "ads_l3_real_momentum_0p5_4g_performance": {
            "min_Pout_dBm": round(float(l3_pout.min()), 2),
            "max_Pout_dBm": round(float(l3_pout.max()), 2),
            "avg_Pout_dBm": round(float(l3_pout.mean()), 2),
            "min_PAE_avs_pct": round(float(l3_pae.min()), 2),
            "max_PAE_avs_pct": round(float(l3_pae.max()), 2),
            "avg_PAE_avs_pct": round(float(l3_pae.mean()), 2),
            "avg_DE_pct": round(float(l3_de.mean()), 2),
            "min_Gain_T_dB": round(float(l3_gt.min()), 2),
            "max_Gain_T_dB": round(float(l3_gt.max()), 2),
            "Gain_ripple_dB": round(float(l3_gt.max() - l3_gt.min()), 2),
            "max_S11_LS_dB": round(float(l3_s11.max()), 2),
            "uncond_stable_10M_12G": sp["uncond_stable_10M_12G"],
            "min_K_10M_12G": round(float(sp["min_K_10M_12G"]), 3),
            "min_mu_10M_12G": round(float(sp["min_mu_10M_12G"]), 3),
        },
        "ads_l3_per_freq_table": [
            {
                "f_ghz": float(summary["f_eval_ghz"][i]),
                "Pred_Pout_dBm": round(float(surr["pout_dbm"][i]), 2),
                "ADS_L3_Pout_dBm": round(float(l3_pout[i]), 2),
                "Pred_PAE_avs_pct": round(float(surr["pae_avs_pct"][i]), 2),
                "ADS_L3_PAE_avs_pct": round(float(l3_pae[i]), 2),
                "ADS_L3_DE_pct": round(float(l3_de[i]), 2),
                "ADS_L3_Gain_T_dB": round(float(l3_gt[i]), 2),
                "Pred_S11_dB": round(float(surr["s11_pa_db"][i]), 2),
                "ADS_L3_S11_dB": round(float(l3_s11[i]), 2),
            }
            for i in range(len(summary["f_eval_ghz"]))
        ],
        "power_compression": {
            k: {"P1dB_dBm": v["P1dB_dBm"], "P3dB_dBm": v["P3dB_dBm"], "peak_PAE_pct": round(float(np.nanmax(_farr(v["pae_avs"]))), 2)}
            for k, v in parsed["powsweeps"].items()
        },
    }

    def _sanitize(o):
        if isinstance(o, float):
            return None if (np.isnan(o) or np.isinf(o)) else o
        if isinstance(o, dict):
            return {kk: _sanitize(vv) for kk, vv in o.items()}
        if isinstance(o, list):
            return [_sanitize(xx) for xx in o]
        return o

    save_signoff_figure(out_dir, summary, surr, real_s, parsed, imn_mask, omn_mask)
    (out_dir / "uwb_0p5_4g_signoff_report.json").write_text(json.dumps(_sanitize(signoff_report), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("\n================ ADS 2026 L3 Sign-Off Summary (0.50 - 4.00 GHz) ================")
    print("EM Audit:", json.dumps(em_audit))
    print("Model vs ADS L1 MAE:", json.dumps(signoff_report["model_vs_ads_l1_mae_active_only"]))
    print("Model vs ADS L3 MAE:", json.dumps(signoff_report["model_vs_ads_l3_mae_end_to_end"]))
    print("ADS L3 Real Performance:", json.dumps(signoff_report["ads_l3_real_momentum_0p5_4g_performance"], indent=2))


if __name__ == "__main__":
    main()
