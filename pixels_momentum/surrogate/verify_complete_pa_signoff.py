# -*- coding: utf-8 -*-
r"""
方向 1（图1-1）：完整二端口像素化 PA 整机真实 ADS Momentum + CG2H40010F PDK 全指标签核！

零理想 Bias-Tee！完整验证一整台真实可落地的 2.0-3.0 GHz 10W GaN 像素化功放整机：
  1. 无界面跑真实 ADS Momentum AFS：同时求解像素化 IMN (.s2p) 与像素化 OMN (.s2p)
  2. 整机电路包含：
       - 真实输入隔直电容 (100 pF) + 像素 IMN (.s2p) + 真实栅极偏置 (22 nH 扼流 + 10 Ohm 阻尼 + 22 pF 旁路) + 稳定网 (Rg=5, Csh=2.2nF, Rsh=22)
       - CG2H40010F 封装大信号模型 (Vgs=-2.63733V, Vds=28V)
       - 真实漏极偏置 (15 nH 贴片扼流含 0.06pF SRF/0.35Ω + 22 pF 旁路含 0.25nH ESL) + 真实输出隔直 (100 pF) + 像素 OMN (.s2p) + 50 Ω 负载
  3. 三项真实 ADS 签核：
       (A) 1 MHz ~ 12 GHz 宽带小信号 S 参数与稳定性：检查带内输入回损 |S11|、|S21|、全频段 K>1 / B1>0 / mu>1（含低频偏置振荡排查！）
       (B) 2.0 ~ 3.0 GHz 大信号扫频 HB：实测 PAE_PA, PAE_avs, DE, Pout, Gain_T, Gain_P, |S11_LS|, HD2, HD3
       (C) 16 ~ 32 dBm 大信号功率扫描 (2.0 / 2.5 / 3.0 GHz)：提取 P1dB、P3dB、AM-AM 与 AM-PM 压缩曲线！
"""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
PIXELS_ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PIXELS_ROOT))

import batch_momentum as bm
from prepare_al_round import DEFAULT_TEMPLATE_RUN, DEFAULT_TEMPLATE_XML, headless_prepare_runs
from verify_candidates import write_touchstone_s2p
from run_hb_signoff import DEFAULT_PDK_DIR, run_netlist_ads


def _common_circuit_body(imn_s2p: Path, omn_s2p: Path, save_dc_currents: bool = True) -> str:
    imn_str = str(imn_s2p.resolve()).replace("\\", "/")
    omn_str = str(omn_s2p.resolve()).replace("\\", "/")
    dc_g = "Short:Is_g vbiasg n_gbus Mode=0 SaveCurrent=yes\n" if save_dc_currents else "Short:Is_g vbiasg n_gbus Mode=0\n"
    dc_d = "Short:Is_d vbiasd n_dbus Mode=0 SaveCurrent=yes\n" if save_dc_currents else "Short:Is_d vbiasd n_dbus Mode=0\n"
    return f'''#uselib "CG2H40010F" , "Packaged_lib_CG2H40010F_schematic"
"Packaged_lib_CG2H40010F_schematic":DUT gate drain 0 RTH=8.0 TBASE=25 VDN=28

; 栅极稳定网
R:Rg gin gate R=5 Ohm Noise=yes
C:Csh gin n_rc C=2.2 nF
R:Rsh n_rc 0 R=22 Ohm Noise=yes

; 真实栅极偏置网络 (22 nH 贴片扼流 + 10 Ohm 低频阻尼 + 22 pF 旁路电容, 零理想 Bias-Tee!)
V_Source:VG vbiasg 0 Type="V_DC" Vdc=-2.637330 V SaveCurrent=1
{dc_g}R:Rgbus n_gbus v_gbyp R=10 Ohm Noise=yes
C:Cgbyp v_gbyp 0 C=22 pF
L:Lgchk v_gbyp n_g1 L=22 nH
R:Rgdmp n_g1 gin R=10 Ohm Noise=yes

; 像素化输入匹配网络 IMN + 真实 100 pF 隔直电容
SnP:IMN rfin imn_out 0 NumPorts=2 File="{imn_str}" Type="touchstone" InterpMode="linear" InterpDom="ri" ExtrapMode="constant"
C:Cinblk imn_out gin C=100 pF

; 真实漏极偏置网络 (15 nH 贴片扼流含 0.06 pF 寄生电容 + 22 pF 贴片旁路含 0.25 nH ESL, 零理想 Bias-Tee!)
V_Source:VD vbiasd 0 Type="V_DC" Vdc=28 V SaveCurrent=1
{dc_d}L:Ldbus n_dbus v_dbyp L=200 nH
R:Rdbyp v_dbyp n_db1 R=0.25 Ohm Noise=yes
L:Ldbyp n_db1 n_db2 L=0.25 nH
C:Cdbyp n_db2 0 C=22 pF
R:Rdchk drain n_dc1 R=0.35 Ohm Noise=yes
L:Ldchk n_dc1 v_dbyp L=15 nH
C:Cdpar drain v_dbyp C=0.06 pF

; 真实 100 pF 输出隔直电容 + 像素化输出匹配网络 OMN
C:Coutblk drain omn_in C=100 pF
SnP:OMN omn_in rfout 0 NumPorts=2 File="{omn_str}" Type="touchstone" InterpMode="linear" InterpDom="ri" ExtrapMode="constant"
'''


def build_full_pa_sp_netlist(imn_s2p: Path, omn_s2p: Path) -> str:
    return f'''; Complete Pixelated PA Small-Signal S-Param & Stability (1 MHz - 12 GHz)
Options ResourceUsage=yes UseNutmegFormat=no EnableOptim=no
{_common_circuit_body(imn_s2p, omn_s2p, save_dc_currents=False)}
Port:P1 rfin 0 Num=1 Z=50 Ohm Noise=yes
Port:P2 rfout 0 Num=2 Z=50 Ohm Noise=yes
S_Param:SP1 CalcS=yes CalcY=no CalcZ=no StatusLevel=2 SweepVar="freq" SweepPlan="SP_plan"
SweepPlan:SP_plan Start=1 MHz Stop=12 GHz Step=20 MHz
aele StabFact1=stab_fact(S);
aele StabMeas1=stab_meas(S);
aele Mu1=mu(S);
'''


def build_full_pa_hb_freq_netlist(imn_s2p: Path, omn_s2p: Path, pavs_dbm: float) -> str:
    return f'''; Complete Pixelated PA Large-Signal Frequency Sweep HB (2.0 - 3.0 GHz)
Options ResourceUsage=yes UseNutmegFormat=no EnableOptim=no
{_common_circuit_body(imn_s2p, omn_s2p, save_dc_currents=True)}
rf_freq = 2.5 GHz
Pavs_dBm = {pavs_dbm}
Port:P1 n_src 0 Num=1 Z=50 Ohm P[1]=dbmtow(Pavs_dBm) Freq[1]=rf_freq Noise=yes
Short:I_In n_src rfin Mode=0 SaveCurrent=yes
Short:I_Load rfout n_load Mode=0 SaveCurrent=yes
Port:P2 n_load 0 Num=2 Z=50 Ohm

HB:HB1 MaxOrder=5 Freq[1]=rf_freq Order[1]=9 StatusLevel=2 FundOversample=2 ConvMode=1 Restart=no
Tran:HB1_tran HB_Sol=1 SteadyState=1 StatusLevel=1 Freq[1]=rf_freq Order[1]=9
Component:tahb_HB1 Module="ATAHB" Type="ModelExtractor" Tran_Analysis="HB1_tran" HB_Analysis="HB1"
ParamSweep:SweepFreq SimInstanceName[1]="HB1" StatusLevel=2 SweepVar="rf_freq" SweepPlan="FreqPlan"
SweepPlan:FreqPlan Start=2.0 GHz Stop=3.0 GHz Step=0.125 GHz Reverse=yes
'''


def build_full_pa_hb_power_netlist(imn_s2p: Path, omn_s2p: Path, freq_ghz: float) -> str:
    return f'''; Complete Pixelated PA Large-Signal Power Sweep (16 - 32 dBm @ {freq_ghz} GHz)
Options ResourceUsage=yes UseNutmegFormat=no EnableOptim=no
{_common_circuit_body(imn_s2p, omn_s2p, save_dc_currents=True)}
rf_freq = {freq_ghz} GHz
Pavs_dBm = 16.0
Port:P1 n_src 0 Num=1 Z=50 Ohm P[1]=dbmtow(Pavs_dBm) Freq[1]=rf_freq Noise=yes
Short:I_In n_src rfin Mode=0 SaveCurrent=yes
Short:I_Load rfout n_load Mode=0 SaveCurrent=yes
Port:P2 n_load 0 Num=2 Z=50 Ohm

HB:HB1 MaxOrder=5 Freq[1]=rf_freq Order[1]=9 StatusLevel=1 FundOversample=2 ConvMode=1 Restart=no
ParamSweep:SweepPow SimInstanceName[1]="HB1" StatusLevel=1 SweepVar="Pavs_dBm" SweepPlan="PowPlan"
SweepPlan:PowPlan Start=16 Stop=32 Step=1
'''


def extract_sp_full(ds) -> dict:
    k_v, b1_v, mu_v = [], [], []
    s11_band, s21_band = None, None
    for bl in ds.values():
        df = bl.to_dataframe()
        if "S[1,1]" in df and "S[2,1]" in df:
            f = np.asarray(df.index, dtype=np.float64)
            m = (f >= 2.0e9) & (f <= 3.0e9)
            s11_band = 20.0 * np.log10(np.maximum(np.abs(df["S[1,1]"].to_numpy(dtype=np.complex128)[m]), 1e-6))
            s21_band = 20.0 * np.log10(np.maximum(np.abs(df["S[2,1]"].to_numpy(dtype=np.complex128)[m]), 1e-6))
            f_band = f[m] / 1e9
        for col in df.columns:
            if "StabFact1" in col:
                k_v.append(df[col].to_numpy(dtype=np.float64))
            if "StabMeas1" in col:
                b1_v.append(df[col].to_numpy(dtype=np.float64))
            if "Mu1" in col:
                mu_v.append(df[col].to_numpy(dtype=np.float64))
    min_k = float(np.nanmin(np.concatenate(k_v))) if k_v else float("nan")
    min_b1 = float(np.nanmin(np.concatenate(b1_v))) if b1_v else float("nan")
    min_mu = float(np.nanmin(np.concatenate(mu_v))) if mu_v else float("nan")
    return {
        "min_K": min_k, "min_B1": min_b1, "min_mu": min_mu,
        "uncond_stable": bool(min_k > 1.0 and min_b1 > 0.0 and min_mu > 1.0),
        "ss_max_S11_dB": float(np.max(s11_band)) if s11_band is not None else float("nan"),
        "ss_min_S21_dB": float(np.min(s21_band)) if s21_band is not None else float("nan"),
        "ss_max_S21_dB": float(np.max(s21_band)) if s21_band is not None else float("nan"),
        "f_band_ghz": f_band if s11_band is not None else np.array([]),
        "s11_band_db": s11_band if s11_band is not None else np.array([]),
        "s21_band_db": s21_band if s21_band is not None else np.array([]),
    }


def extract_hb_sweep(ds, sweep_col: str, fixed_pavs: float = None) -> dict:
    bl = next(b for b in ds.values() if b.name.endswith(".HB") and not b.name.startswith("aele_"))
    df = bl.to_dataframe().reset_index()
    if "harmindex" in df.columns:
        h_idx = df["harmindex"].to_numpy(dtype=np.int64)
    else:
        # 定频功率扫描时 ADS 用 'freq' 索引各次谐波 (0, f0, 2f0, 3f0...)
        uniq_f = np.sort(df["freq"].unique())
        f_map = {fv: idx for idx, fv in enumerate(uniq_f)}
        h_idx = df["freq"].map(f_map).to_numpy(dtype=np.int64)
    df = df.assign(_h=h_idx)
    dc = df[df["_h"] == 0].sort_values(sweep_col)
    h1 = df[df["_h"] == 1].sort_values(sweep_col)
    h2 = df[df["_h"] == 2].sort_values(sweep_col)
    h3 = df[df["_h"] == 3].sort_values(sweep_col)

    x_axis = h1[sweep_col].to_numpy(dtype=np.float64)
    v_l = h1["rfout"].to_numpy(dtype=np.complex128)
    i_l = h1["I_Load.i"].to_numpy(dtype=np.complex128)
    v_i = h1["rfin"].to_numpy(dtype=np.complex128)
    i_i = h1["I_In.i"].to_numpy(dtype=np.complex128)
    pdc_w = np.real(
        dc["vbiasd"].to_numpy(dtype=np.complex128) * dc["Is_d.i"].to_numpy(dtype=np.complex128)
        + dc["vbiasg"].to_numpy(dtype=np.complex128) * dc["Is_g.i"].to_numpy(dtype=np.complex128)
    )
    pdel_w = 0.5 * np.real(v_l * np.conj(i_l))
    pin_w = 0.5 * np.real(v_i * np.conj(i_i))

    pavs_arr = np.full_like(x_axis, fixed_pavs) if fixed_pavs is not None else x_axis
    pavs_w = 10.0 ** ((pavs_arr - 30.0) / 10.0)
    pdel_dbm = 10.0 * np.log10(np.maximum(pdel_w, 1e-12)) + 30.0
    de_pct = 100.0 * pdel_w / np.maximum(pdc_w, 1e-9)
    pae_pct = 100.0 * (pdel_w - pin_w) / np.maximum(pdc_w, 1e-9)
    pae_avs_pct = 100.0 * (pdel_w - pavs_w) / np.maximum(pdc_w, 1e-9)
    gain_t = pdel_dbm - pavs_arr
    gain_p = 10.0 * np.log10(np.maximum(pdel_w, 1e-12) / np.maximum(pin_w, 1e-12))

    z_in = v_i / np.where(np.abs(i_i) > 1e-9, i_i, 1e-9)
    s11_ls_db = 20.0 * np.log10(np.maximum(np.abs((z_in - 50.0) / (z_in + 50.0)), 1e-5))
    phase_deg = np.rad2deg(np.unwrap(np.angle(v_l / np.where(np.abs(v_i) > 1e-9, v_i, 1e-9))))
    am_pm_deg = phase_deg - phase_deg[0]

    p2_w = 0.5 * np.real(h2["rfout"].to_numpy(dtype=np.complex128) * np.conj(h2["I_Load.i"].to_numpy(dtype=np.complex128)))
    p3_w = 0.5 * np.real(h3["rfout"].to_numpy(dtype=np.complex128) * np.conj(h3["I_Load.i"].to_numpy(dtype=np.complex128)))
    hd2 = 10.0 * np.log10(np.maximum(p2_w, 1e-15) / np.maximum(pdel_w, 1e-12))
    hd3 = 10.0 * np.log10(np.maximum(p3_w, 1e-15) / np.maximum(pdel_w, 1e-12))

    return {
        "x": x_axis, "Pout_dBm": pdel_dbm, "PAE_pct": pae_pct, "PAE_avs_pct": pae_avs_pct,
        "DE_pct": de_pct, "Gain_T_dB": gain_t, "Gain_P_dB": gain_p,
        "S11_LS_dB": s11_ls_db, "AM_PM_deg": am_pm_deg, "HD2_dBc": hd2, "HD3_dBc": hd3,
    }


def extract_p1_p3(pow_hb: dict) -> dict:
    gt = pow_hb["Gain_T_dB"]
    pout = pow_hb["Pout_dBm"]
    g_lin = float(gt[0])
    comp = g_lin - gt
    p1 = float(np.interp(1.0, comp, pout)) if np.nanmax(comp) >= 1.0 else float("nan")
    p3 = float(np.interp(3.0, comp, pout)) if np.nanmax(comp) >= 3.0 else float("nan")
    return {"Gain_lin_dB": g_lin, "P1dB_dBm": p1, "P3dB_dBm": p3, "Peak_PAE_avs": float(np.nanmax(pow_hb["PAE_avs_pct"]))}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--ga-dir", type=Path, default=HERE / "full_pa" / "ga_complete_pa")
    parser.add_argument("--max-candidates", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--out-dir", type=Path, default=HERE / "full_pa" / "signoff_complete_pa")
    args = parser.parse_args()

    imn_masks = np.load(args.ga_dir / "complete_pa_imn_top.npy", allow_pickle=False).astype(np.uint8)[: args.max_candidates]
    omn_masks = np.load(args.ga_dir / "complete_pa_omn_top.npy", allow_pickle=False).astype(np.uint8)[: args.max_candidates]
    gs = json.loads((args.ga_dir / "complete_pa_ga_summary.json").read_text(encoding="utf-8"))["top_candidates"][: args.max_candidates]

    # 1) 合并全部待求 EM 的 IMN + OMN 掩码一次性独占跑 Momentum AFS（零并发冲突！）
    n_c = len(imn_masks)
    all_masks = np.concatenate([imn_masks, omn_masks], axis=0)
    em_dir = args.out_dir / "em_batch"
    em_dir.mkdir(parents=True, exist_ok=True)
    plan_fp = em_dir / "pixels_plan.npy"
    np.save(plan_fp, all_masks, allow_pickle=False)
    headless_prepare_runs(all_masks, em_dir / "runs", DEFAULT_TEMPLATE_RUN, DEFAULT_TEMPLATE_XML)
    print(f"\n[CompletePA-Signoff] 1) 启动真实 ADS Momentum AFS 求解 {n_c} 套完整 PA 的 IMN+OMN (共 {len(all_masks)} 个全波版图)...", flush=True)
    bm.main([
        "solve", "--plan", str(plan_fp), "--runs", str(em_dir / "runs"), "--results", str(em_dir / "results"),
        "--jobs", str(args.jobs), "--threads", str(args.threads), "--sweep-mode", "afs",
    ])

    s2p_dir = args.out_dir / "s2p"
    s2p_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    all_res = []

    for i in range(n_c):
        name = f"complete_pa_rank{i+1:02d}"
        pavs = float(gs[i]["pavs_dbm"])
        with np.load(em_dir / "results" / "samples" / f"px_{i:04d}.npz", allow_pickle=False) as d_i:
            f_i, s6_i = d_i["freq_hz"], d_i["s6"]
        with np.load(em_dir / "results" / "samples" / f"px_{n_c + i:04d}.npz", allow_pickle=False) as d_o:
            f_o, s6_o = d_o["freq_hz"], d_o["s6"]

        imn_s2p = s2p_dir / f"{name}_IMN.s2p"
        omn_s2p = s2p_dir / f"{name}_OMN.s2p"
        write_touchstone_s2p(imn_s2p, f_i, s6_i, comment=f"{name} IMN")
        write_touchstone_s2p(omn_s2p, f_o, s6_o, comment=f"{name} OMN")

        cdir = args.out_dir / name
        print(f"\n[CompletePA-Signoff] 2) 正在全指标签核 {name} (Pavs={pavs:.1f} dBm, 零理想 Bias-Tee)...", flush=True)
        with run_netlist_ads(f"{name}_sp", build_full_pa_sp_netlist(imn_s2p, omn_s2p), cdir / "sp", DEFAULT_PDK_DIR) as ds_sp:
            sp = extract_sp_full(ds_sp)
        with run_netlist_ads(f"{name}_hb", build_full_pa_hb_freq_netlist(imn_s2p, omn_s2p, pavs), cdir / "hb_freq", DEFAULT_PDK_DIR) as ds_hb:
            hb_f = extract_hb_sweep(ds_hb, "rf_freq", fixed_pavs=pavs)

        # 对中心频点 2.5 GHz（及 2.0/3.0 GHz）跑大信号功率压缩扫频 (16-32 dBm)
        pow_curves = {}
        for f_p in (2.0, 2.5, 3.0):
            with run_netlist_ads(f"{name}_p{int(f_p*10)}", build_full_pa_hb_power_netlist(imn_s2p, omn_s2p, f_p), cdir / f"hb_pow_{f_p:.1f}G", DEFAULT_PDK_DIR) as ds_p:
                pow_curves[f_p] = extract_hb_sweep(ds_p, "Pavs_dBm", fixed_pavs=None)
        p_mid = extract_p1_p3(pow_curves[2.5])

        row = {
            "candidate": name,
            "Pavs_dBm": pavs,
            "pred_avg_PAE_avs": gs[i]["avg_PAE_avs"],
            "real_min_PAE": float(np.nanmin(hb_f["PAE_pct"])),
            "real_avg_PAE": float(np.nanmean(hb_f["PAE_pct"])),
            "real_max_PAE": float(np.nanmax(hb_f["PAE_pct"])),
            "real_min_PAE_avs": float(np.nanmin(hb_f["PAE_avs_pct"])),
            "real_avg_PAE_avs": float(np.nanmean(hb_f["PAE_avs_pct"])),
            "real_min_Pout": float(np.nanmin(hb_f["Pout_dBm"])),
            "real_max_Pout": float(np.nanmax(hb_f["Pout_dBm"])),
            "real_min_Gain_T": float(np.nanmin(hb_f["Gain_T_dB"])),
            "real_max_Gain_T": float(np.nanmax(hb_f["Gain_T_dB"])),
            "real_max_S11_LS_dB": float(np.nanmax(hb_f["S11_LS_dB"])),
            "ss_max_S11_dB": sp["ss_max_S11_dB"],
            "real_max_HD2_dBc": float(np.nanmax(hb_f["HD2_dBc"])),
            "P1dB_2p5G_dBm": p_mid["P1dB_dBm"],
            "P3dB_2p5G_dBm": p_mid["P3dB_dBm"],
            "Gain_lin_2p5G_dB": p_mid["Gain_lin_dB"],
            "min_K": sp["min_K"],
            "min_mu": sp["min_mu"],
            "uncond_stable": sp["uncond_stable"],
        }
        rows.append(row)
        all_res.append({"name": name, "row": row, "sp": sp, "hb_f": hb_f, "pow": pow_curves})
        print(
            f"  -> Real Full-PA: PAE={row['real_min_PAE']:.1f}~{row['real_max_PAE']:.1f}% (PAE_avs avg {row['real_avg_PAE_avs']:.1f}%, pred {row['pred_avg_PAE_avs']:.1f}%) | "
            f"Pout={row['real_min_Pout']:.2f}~{row['real_max_Pout']:.2f} dBm | Gt={row['real_min_Gain_T']:.1f}~{row['real_max_Gain_T']:.1f} dB | "
            f"S11_LS<={row['real_max_S11_LS_dB']:.1f} dB (SS<={row['ss_max_S11_dB']:.1f} dB) | P1dB={row['P1dB_2p5G_dBm']:.1f}/P3dB={row['P3dB_2p5G_dBm']:.1f} dBm | "
            f"K>={row['min_K']:.2f}, mu>={row['min_mu']:.2f}",
            flush=True,
        )

    csv_out = args.out_dir / "complete_pa_signoff_summary.csv"
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # 绘完整二端口 PA 整机签核综合图 (2×3: 频扫 PAE / Pout / Gain_T+S11 + 冠军功率压缩曲线 P1dB/P3dB/AM-PM)
    best_idx = int(np.argmax([0.6 * r["real_min_PAE_avs"] + 0.4 * r["real_avg_PAE_avs"] - 3.0 * max(0.0, 39.8 - r["real_min_Pout"]) for r in rows]))
    best = all_res[best_idx]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), dpi=140)

    for res in all_res:
        fg = res["hb_f"]["x"] / 1e9
        r = res["row"]
        lbl = f"{res['name']} (Pavs={r['Pavs_dBm']:.1f}, K>{r['min_K']:.2f})"
        axes[0, 0].plot(fg, res["hb_f"]["PAE_avs_pct"], "o-", lw=1.6, ms=4, label=lbl)
        axes[0, 1].plot(fg, res["hb_f"]["Pout_dBm"], "o-", lw=1.6, ms=4, label=res["name"])
        axes[0, 2].plot(fg, res["hb_f"]["S11_LS_dB"], "o-", lw=1.6, ms=4, label=f"{res['name']} LS S11")
    axes[0, 0].set_title("Complete PA: Real ADS HB System PAE_avs (%)")
    axes[0, 0].set_ylabel("PAE_avs (%)")
    axes[0, 1].set_title("Complete PA: Real ADS HB Pout (dBm)")
    axes[0, 1].set_ylabel("Pout (dBm)")
    axes[0, 2].axhline(-10.0, color="r", ls="--", lw=1.2, label="-10 dB Spec")
    axes[0, 2].set_title("Complete PA: Large-Signal Input |S11| (dB)")
    axes[0, 2].set_ylabel("|S11_LS| (dB)")
    for ax in axes[0]:
        ax.set_xlabel("Frequency (GHz)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)

    # 下排：冠军整机的宽带增益对比 + 2.0/2.5/3.0 GHz 大信号功率扫描 (Gain/PAE vs Pout + AM-PM)
    fg = best["hb_f"]["x"] / 1e9
    axes[1, 0].plot(fg, best["hb_f"]["Gain_T_dB"], "ro-", lw=1.8, label="Large-Signal Gain_T (dB)")
    axes[1, 0].plot(best["sp"]["f_band_ghz"], best["sp"]["s21_band_db"], "b--", lw=1.5, label="Small-Signal |S21| (dB)")
    axes[1, 0].plot(best["sp"]["f_band_ghz"], best["sp"]["s11_band_db"], "m:", lw=1.5, label="Small-Signal |S11| (dB)")
    axes[1, 0].axhline(-10.0, color="gray", ls=":", lw=1.0)
    axes[1, 0].set_title(f"Champion {best['name']}: Gain & Small-Signal S-Params")
    axes[1, 0].set_xlabel("Frequency (GHz)")
    axes[1, 0].set_ylabel("dB")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=7)

    for f_p, col in ((2.0, "b"), (2.5, "r"), (3.0, "g")):
        pw = best["pow"][f_p]
        axes[1, 1].plot(pw["x"], pw["PAE_avs_pct"], f"{col}o-", lw=1.6, ms=3, label=f"{f_p:.1f} GHz PAE_avs")
        axes[1, 2].plot(pw["x"], pw["Gain_T_dB"], f"{col}s-", lw=1.6, ms=3, label=f"{f_p:.1f} GHz Gain_T")
    axes[1, 1].set_title(f"{best['name']}: Power Sweep PAE_avs vs Pavs")
    axes[1, 1].set_xlabel("Input Available Power Pavs (dBm)")
    axes[1, 1].set_ylabel("PAE_avs (%)")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(fontsize=8)

    axes[1, 2].set_title(f"{best['name']}: Gain Compression (2.5G P1dB={best['row']['P1dB_2p5G_dBm']:.1f}, P3dB={best['row']['P3dB_2p5G_dBm']:.1f} dBm)")
    axes[1, 2].set_xlabel("Input Available Power Pavs (dBm)")
    axes[1, 2].set_ylabel("Transducer Gain G_T (dB)")
    axes[1, 2].grid(True, alpha=0.3)
    axes[1, 2].legend(fontsize=8)

    plt.tight_layout()
    plot_out = args.out_dir / "complete_pa_signoff_report.png"
    plt.savefig(plot_out, dpi=150)
    plt.close(fig)
    print(f"\n[Done] 完整二端口像素 PA 整机签核完成 -> {csv_out} & {plot_out}", flush=True)


if __name__ == "__main__":
    main()
