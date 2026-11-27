# -*- coding: utf-8 -*-
r"""
阶段 5B：将真实像素 OMN (.s2p) 接入 CG2H40010F 跑 ADS 大信号谐波平衡 (HB) + 全频段稳定性签核。

电路拓扑严格沿用 Phase 1 已验证的 CG2H40010F_Phase1_wrk 基准（baseline_sp.net / target_2GHz.net）：
  - 器件: CG2H40010F 封装大信号模型 (RTH=8.0, TBASE=25, VDN=28)
  - 偏置: Vgs = -2.637330 V, Vds = 28 V（理想隔直/扼流与 Phase 1 一致）
  - 稳定性网络: 栅极串联 Rg = 5 Ohm + 并联 RC (Csh = 2.2 nF, Rsh = 22 Ohm)
  - 输出匹配: 用真实 Momentum 导出的像素版图 .s2p 替换理想 Load-Pull Tuner，后端接 50 Ohm 负载
  - 仿真项目:
      1) S 参数全频段稳定性校验 (10 MHz ~ 12 GHz): 检查 StabFact K > 1, StabMeas B1 > 0
      2) 大信号 HB 扫频 (默认 2.0 ~ 3.0 GHz 或 2.0 ~ 4.0 GHz, Pavs = 32 dBm): 提取 Pout, PAE, DE, Gain
      3) 自动叠加 Phase 1 Load-Pull 理论天花板 (load_pull_summary.csv) 绘对比图

注意：请在本地 Momentum 批量求解任务结束后再运行本脚本，避免争抢 ADS License 与 CPU。

用法：
  & "ads-python" run_hb_signoff.py `
    --s2p-dir "signoff_em\s2p" --band-mode 2to3 --max-candidates 5
"""

from argparse import ArgumentParser
import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
PIXELS_ROOT = HERE.parent
DEFAULT_PDK_DIR = Path(os.environ.get("RF_ADS_PDK_DIR", "CG2H40010F")).resolve()
DEFAULT_LP_SUMMARY = PIXELS_ROOT.parent / "load_pull_summary.csv"


def build_sp_stability_netlist(s2p_path: Path) -> str:
    s2p_str = str(s2p_path.resolve()).replace("\\", "/")
    return f'''; Pixel OMN + CG2H40010F S-Parameter & Unconditional Stability Signoff
Options ResourceUsage=yes UseNutmegFormat=no EnableOptim=no
#uselib "CG2H40010F" , "Packaged_lib_CG2H40010F_schematic"
"Packaged_lib_CG2H40010F_schematic":DUT gate drain 0 RTH=8.0 TBASE=25 VDN=28
R:Rg gin gate R=5 Ohm Noise=yes
C:Csh gin n_rc C=2.2 nF
R:Rsh n_rc 0 R=22 Ohm Noise=yes
Short:GateFeed vbiasg gin Mode=-1
Short:DrainFeed vbiasd drain Mode=-1
V_Source:VG vbiasg 0 Type="V_DC" Vdc=-2.637330 V SaveCurrent=1
V_Source:VD vbiasd 0 Type="V_DC" Vdc=28 V SaveCurrent=1
Short:InputBlock rfin gin Mode=1
Short:OutputBlock drain omn_in Mode=1
SnP:OMN omn_in rfout 0 NumPorts=2 File="{s2p_str}" Type="touchstone" InterpMode="linear" InterpDom="ri" ExtrapMode="constant"
Port:P1 rfin 0 Num=1 Z=50 Ohm Noise=yes
Port:P2 rfout 0 Num=2 Z=50 Ohm Noise=yes
S_Param:SP1 CalcS=yes CalcY=no CalcZ=no StatusLevel=2 SweepVar="freq" SweepPlan="SP1_stim"
SweepPlan:SP1_stim Start=10 MHz Stop=12 GHz Step=25 MHz
aele StabFact1=stab_fact(S);
aele StabMeas1=stab_meas(S);
'''


def build_hb_sweep_netlist(s2p_path: Path, f_start_ghz: float, f_stop_ghz: float, f_step_ghz: float, pavs_dbm: float) -> str:
    s2p_str = str(s2p_path.resolve()).replace("\\", "/")
    return f'''; Pixel OMN + CG2H40010F Large-Signal Harmonic Balance Signoff
Options ResourceUsage=yes UseNutmegFormat=no EnableOptim=no
#uselib "CG2H40010F" , "Packaged_lib_CG2H40010F_schematic"
"Packaged_lib_CG2H40010F_schematic":DUT gate drain 0 RTH=8.0 TBASE=25 VDN=28
R:Rg gin gate R=5 Ohm Noise=yes
C:Csh gin n_rc C=2.2 nF
R:Rsh n_rc 0 R=22 Ohm Noise=yes

V_Source:VG vbiasg 0 Type="V_DC" Vdc=-2.637330 V SaveCurrent=1
V_Source:VD vbiasd 0 Type="V_DC" Vdc=28 V SaveCurrent=1
Short:Is_g vbiasg g_choke Mode=0 SaveCurrent=yes
Short:Is_d vbiasd d_choke Mode=0 SaveCurrent=yes
Short:GateFeed g_choke gin Mode=-1
Short:DrainFeed d_choke drain Mode=-1

Short:InputBlock rfin gin Mode=1
Short:OutputBlock drain omn_in Mode=1
SnP:OMN omn_in rfout 0 NumPorts=2 File="{s2p_str}" Type="touchstone" InterpMode="linear" InterpDom="ri" ExtrapMode="constant"

rf_freq = {f_start_ghz} GHz
Pavs_dBm = {pavs_dbm}
Port:P1 n_src 0 Num=1 Z=50 Ohm P[1]=dbmtow(Pavs_dBm) Freq[1]=rf_freq Noise=yes
Short:I_In n_src rfin Mode=0 SaveCurrent=yes
Short:I_Load rfout n_load Mode=0 SaveCurrent=yes
Port:P2 n_load 0 Num=2 Z=50 Ohm

HB:HB1 MaxOrder=5 Freq[1]=rf_freq Order[1]=9 StatusLevel=2 FundOversample=2 Restart=no
ParamSweep:SweepFreq SimInstanceName[1]="HB1" StatusLevel=2 SweepVar="rf_freq" SweepPlan="FreqPlan"
SweepPlan:FreqPlan Start={f_start_ghz} GHz Stop={f_stop_ghz} GHz Step={f_step_ghz} GHz
'''


def run_netlist_ads(name: str, net: str, run_dir: Path, pdk_dir: Path):
    from keysight.edatoolbox import ads
    from keysight.ads import dataset

    run_dir.mkdir(parents=True, exist_ok=True)
    net_file = run_dir / f"{name}.net"
    log_file = run_dir / f"{name}.log"
    net_file.write_text(net, encoding="utf-8")
    try:
        ads.CircuitSimulator().run_netlist(
            net,
            output_dir=str(run_dir),
            output_file=str(log_file),
            netlist_file=str(net_file),
            dataset_name=name,
            pdk_dirs=[str(pdk_dir)],
        )
    except Exception:
        if log_file.exists():
            print(log_file.read_text(errors="replace")[-2500:])
        raise
    ds_file = next(p for p in (run_dir / f"{name}.ds", run_dir / f"{name}.net.ds") if p.exists())
    return dataset.open(str(ds_file))


def extract_sp_stability(ds) -> dict:
    k_vals, b1_vals = [], []
    for bl in ds.values():
        df = bl.to_dataframe()
        for col in df.columns:
            if "StabFact1" in col:
                k_vals.append(df[col].to_numpy(dtype=np.float64))
            if "StabMeas1" in col:
                b1_vals.append(df[col].to_numpy(dtype=np.float64))
    min_k = float(np.nanmin(np.concatenate(k_vals))) if k_vals else float("nan")
    min_b1 = float(np.nanmin(np.concatenate(b1_vals))) if b1_vals else float("nan")
    return {"min_K": min_k, "min_B1": min_b1, "uncond_stable": bool(min_k > 1.0 and min_b1 > 0.0)}


def extract_hb_metrics(ds, pavs_dbm: float) -> dict:
    """直接从 SweepFreq.HB1.HB 谐波复电压/复电流精确计算 Pout, PAE, DE, 增益与谐波抑制。"""
    hb_block = None
    for bl in ds.values():
        if bl.name.endswith(".HB") and not bl.name.startswith("aele_"):
            hb_block = bl
            break
    if hb_block is None:
        raise RuntimeError(f"未能从 HB 数据集中找到 .HB 块，已有块: {list(ds.keys())}")

    df = hb_block.to_dataframe().reset_index()
    dc = df[df["harmindex"] == 0].sort_values("rf_freq")
    h1 = df[df["harmindex"] == 1].sort_values("rf_freq")
    h2 = df[df["harmindex"] == 2].sort_values("rf_freq")
    h3 = df[df["harmindex"] == 3].sort_values("rf_freq")

    freqs = h1["rf_freq"].to_numpy(dtype=np.float64)
    v_load = h1["rfout"].to_numpy(dtype=np.complex128)
    i_load = h1["I_Load.i"].to_numpy(dtype=np.complex128)
    v_in = h1["rfin"].to_numpy(dtype=np.complex128)
    i_in = h1["I_In.i"].to_numpy(dtype=np.complex128)

    v_d0 = dc["vbiasd"].to_numpy(dtype=np.complex128)
    i_d0 = dc["Is_d.i"].to_numpy(dtype=np.complex128)
    v_g0 = dc["vbiasg"].to_numpy(dtype=np.complex128)
    i_g0 = dc["Is_g.i"].to_numpy(dtype=np.complex128)

    pdel_w = 0.5 * np.real(v_load * np.conj(i_load))
    pin_w = 0.5 * np.real(v_in * np.conj(i_in))
    pdc_w = np.real(v_d0 * i_d0 + v_g0 * i_g0)

    pdel_dbm = 10.0 * np.log10(np.maximum(pdel_w, 1e-12)) + 30.0
    de_pct = 100.0 * pdel_w / np.maximum(pdc_w, 1e-9)
    pae_pct = 100.0 * (pdel_w - pin_w) / np.maximum(pdc_w, 1e-9)
    gain_t_db = pdel_dbm - pavs_dbm
    gain_p_db = 10.0 * np.log10(np.maximum(pdel_w, 1e-12) / np.maximum(pin_w, 1e-12))

    # 2/3 次谐波抑制 (dBc)
    p2_w = 0.5 * np.real(h2["rfout"].to_numpy(dtype=np.complex128) * np.conj(h2["I_Load.i"].to_numpy(dtype=np.complex128)))
    p3_w = 0.5 * np.real(h3["rfout"].to_numpy(dtype=np.complex128) * np.conj(h3["I_Load.i"].to_numpy(dtype=np.complex128)))
    hd2_dbc = 10.0 * np.log10(np.maximum(p2_w, 1e-15) / np.maximum(pdel_w, 1e-12))
    hd3_dbc = 10.0 * np.log10(np.maximum(p3_w, 1e-15) / np.maximum(pdel_w, 1e-12))

    return {
        "freq_hz": freqs,
        "Pdel_dBm": pdel_dbm,
        "PAE_pct": pae_pct,
        "DE_pct": de_pct,
        "Gain_T_dB": gain_t_db,
        "Gain_P_dB": gain_p_db,
        "Pdc_W": pdc_w,
        "HD2_dBc": hd2_dbc,
        "HD3_dBc": hd3_dbc,
    }


def load_lp_ceiling(csv_path: Path):
    if not csv_path.exists():
        return None
    f, pout, pae, de = [], [], [], []
    with open(csv_path, "r", encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            f.append(float(r["Fundamental_Hz"]) / 1e9)
            pout.append(float(r["Pout_dBm"]))
            pae.append(float(r["PAE_percent"]))
            de.append(float(r["DrainEfficiency_percent"]))
    return {"f_ghz": np.array(f), "pout": np.array(pout), "pae": np.array(pae), "de": np.array(de)}


def plot_hb_comparison(all_results: list, lp_ceil, save_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=140)
    for res in all_results:
        f_g = res["hb"]["freq_hz"] / 1e9
        lbl = f"{res['name']} (K>{res['stab']['min_K']:.2f})"
        axes[0].plot(f_g, res["hb"]["PAE_pct"], "o-", lw=1.6, ms=4, label=lbl)
        axes[1].plot(f_g, res["hb"]["Pdel_dBm"], "o-", lw=1.6, ms=4, label=lbl)
        axes[2].plot(f_g, res["hb"]["Gain_P_dB"], "o-", lw=1.6, ms=4, label=lbl)

    if lp_ceil is not None:
        axes[0].plot(lp_ceil["f_ghz"], lp_ceil["pae"], "k--*", lw=1.8, ms=7, label="Load-Pull Ceiling")
        axes[1].plot(lp_ceil["f_ghz"], lp_ceil["pout"], "k--*", lw=1.8, ms=7, label="Load-Pull Ceiling")

    axes[0].set_title("Large-Signal PAE (%) vs Frequency")
    axes[0].set_ylabel("PAE (%)")
    axes[1].set_title("Output Power Pout (dBm) vs Frequency")
    axes[1].set_ylabel("Pout (dBm)")
    axes[2].set_title("Operating Power Gain Gp (dB) vs Frequency")
    axes[2].set_ylabel("Gain Gp (dB)")
    for ax in axes:
        ax.set_xlabel("Frequency (GHz)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[Plot] 整机 HB 签核对比图已保存 -> {save_path}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--s2p-dir", type=Path, default=HERE / "signoff_em" / "s2p")
    parser.add_argument("--band-mode", choices=("2to3", "2to4"), default="2to3")
    parser.add_argument("--f-step-ghz", type=float, default=0.125)
    parser.add_argument("--pavs-dbm", type=float, default=32.0, help="输入可用功率，默认与 Phase 1 Load-Pull 一致 (32 dBm)")
    parser.add_argument("--max-candidates", type=int, default=5)
    parser.add_argument("--pdk-dir", type=Path, default=DEFAULT_PDK_DIR)
    parser.add_argument("--lp-summary", type=Path, default=DEFAULT_LP_SUMMARY)
    parser.add_argument("--out-dir", type=Path, default=HERE / "signoff_hb")
    args = parser.parse_args()

    s2p_files = sorted(args.s2p_dir.glob("*.s2p"))[: args.max_candidates]
    if not s2p_files:
        raise FileNotFoundError(f"在 {args.s2p_dir} 下未找到任何 .s2p 文件，请先运行 verify_candidates.py")

    f_start = 2.0
    f_stop = 3.0 if args.band_mode == "2to3" else 4.0
    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    summary_rows = []
    for s2p in s2p_files:
        name = s2p.stem
        cand_dir = args.out_dir / name
        print(f"\n[HB Signoff] 正在验证 {name} ({f_start}-{f_stop} GHz, Pavs={args.pavs_dbm} dBm)...")

        with run_netlist_ads(f"{name}_sp", build_sp_stability_netlist(s2p), cand_dir / "sp", args.pdk_dir) as ds_sp:
            stab = extract_sp_stability(ds_sp)

        hb_net = build_hb_sweep_netlist(s2p, f_start, f_stop, args.f_step_ghz, args.pavs_dbm)
        with run_netlist_ads(f"{name}_hb", hb_net, cand_dir / "hb", args.pdk_dir) as ds_hb:
            hb = extract_hb_metrics(ds_hb, args.pavs_dbm)

        all_results.append({"name": name, "stab": stab, "hb": hb})
        row = {
            "candidate": name,
            "band_ghz": f"{f_start}-{f_stop}",
            "min_PAE_pct": float(np.min(hb["PAE_pct"])),
            "avg_PAE_pct": float(np.mean(hb["PAE_pct"])),
            "max_PAE_pct": float(np.max(hb["PAE_pct"])),
            "min_DE_pct": float(np.min(hb["DE_pct"])),
            "avg_DE_pct": float(np.mean(hb["DE_pct"])),
            "max_DE_pct": float(np.max(hb["DE_pct"])),
            "min_Pout_dBm": float(np.min(hb["Pdel_dBm"])),
            "max_Pout_dBm": float(np.max(hb["Pdel_dBm"])),
            "min_Gain_P_dB": float(np.min(hb["Gain_P_dB"])),
            "max_HD2_dBc": float(np.max(hb["HD2_dBc"])),
            "min_K": stab["min_K"],
            "min_B1": stab["min_B1"],
            "uncond_stable": stab["uncond_stable"],
        }
        summary_rows.append(row)
        print(
            f"  -> PAE: {row['min_PAE_pct']:.1f}%~{row['max_PAE_pct']:.1f}% (avg {row['avg_PAE_pct']:.1f}%) | "
            f"DE: {row['min_DE_pct']:.1f}%~{row['max_DE_pct']:.1f}% | "
            f"Pout: {row['min_Pout_dBm']:.1f}~{row['max_Pout_dBm']:.1f} dBm | "
            f"Gp>={row['min_Gain_P_dB']:.1f} dB | min_K={row['min_K']:.3f} ({'STABLE' if row['uncond_stable'] else 'CHECK!'})"
        )

    csv_out = args.out_dir / "hb_signoff_summary.csv"
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    lp_ceil = load_lp_ceiling(args.lp_summary)
    plot_hb_comparison(all_results, lp_ceil, args.out_dir / "hb_signoff_report.png")
    print(f"\n[Done] HB 整机签核汇总 -> {csv_out}")


if __name__ == "__main__":
    main()
