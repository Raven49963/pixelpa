# -*- coding: utf-8 -*-
r"""
Sub-6G 超宽带 (0.50 - 4.20 GHz, 3 倍频程) 完整二端口 CG2H40010F 大信号 Source-Pull + Load-Pull 数据采集。

针对 0.5-4.0 GHz 超宽带 PA 物理特性做了 3 项关键升级：
  1. 选频 RC-RL 宽带稳定核心 (Rg=6.8Ω || Cg=3.9pF + 分路 Csh=2.2nF + Rsh=27Ω + Lsh=2.7nH)：
     10MHz-12GHz 全带无条件稳定 (min K = 1.253)，且 4.0 GHz MAG 达 14.31 dB (+4.1 dB!)；
  2. 宽动态驱动功率采样：覆盖 Pavs = 17.5 ~ 33.0 dBm（匹配 0.5 GHz 高增益 22 dB 与 4.0 GHz 14 dB 的宽动态驱动需求）；
  3. 3 倍频程谐波通带重叠采样：在 0.5-2.0 GHz 频段，2f0/3f0 落在 1.0-4.0 GHz 通带内，因此 |Gl2|, |Gl3|
     必须均匀覆盖通带匹配区 [0.05, 0.85] 与阻带反射区 [0.55, 0.96]，绝不能假设纯窄带高反射谐波终端！

4 进程并行采集 16,000 点约需 60-90 秒（零 EM 仿真开销）。
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import os
from pathlib import Path
import time

import numpy as np


HERE = Path(__file__).resolve().parent
PIXELS_ROOT = HERE.parent
DEFAULT_PDK_DIR = Path(os.environ.get("RF_ADS_PDK_DIR", "CG2H40010F")).resolve()


def _sample_uwb_pa_points(n_total: int, seed: int, em_npz_paths: list):
    rng = np.random.default_rng(seed)
    all_s6 = []
    freq_hz = None
    for p in em_npz_paths:
        if p.exists():
            with np.load(p, allow_pickle=False) as d:
                all_s6.append(np.asarray(d["s6"], dtype=np.float64))
                freq_hz = np.asarray(d["freq_hz"], dtype=np.float64)
    s6_cat = np.concatenate(all_s6, axis=0) if all_s6 else None
    s11_all = (s6_cat[:, :, 0] + 1j * s6_cat[:, :, 1]) if s6_cat is not None else None
    s22_all = (s6_cat[:, :, 4] + 1j * s6_cat[:, :, 5]) if s6_cat is not None else None

    def interp_clip(vec, f_t, max_mag=0.95):
        g = complex(np.interp(f_t, freq_hz, vec.real), np.interp(f_t, freq_hz, vec.imag))
        if abs(g) > max_mag:
            g *= max_mag / abs(g)
        return g

    pts = []
    for i in range(n_total):
        # 55% 对数均匀采样（保证 0.5-1.5 GHz 低频倍频程分辨率），45% 线性均匀采样（保证 1.5-4.2 GHz 密度）
        if rng.random() < 0.55:
            f0 = float(np.exp(rng.uniform(np.log(0.48e9), np.log(4.20e9))))
        else:
            f0 = float(rng.uniform(0.48e9, 4.20e9))

        # 频率自适应驱动功率分布：低频增益高、低驱动也进压缩；高频需要更高驱动，同时覆盖全带交叠区
        f_ghz = f0 / 1e9
        p_center = 24.5 + 1.45 * f_ghz  # 0.5GHz -> ~25.2 dBm, 4.0GHz -> ~30.3 dBm
        if rng.random() < 0.72:
            pavs = float(np.clip(rng.normal(p_center, 3.0), 17.5, 33.2))
        else:
            pavs = float(rng.uniform(17.5, 33.2))

        # 1) 源反射系数 Gs1, Gs2（覆盖混合集总+像素 IMN 在 0.5-4.2 GHz 呈现的全 Smith 实用区域）
        if s22_all is not None and (i % 3 == 0):
            idx_s = int(rng.integers(len(s22_all)))
            gs1 = interp_clip(s22_all[idx_s], f0, max_mag=0.86)
            gs2 = interp_clip(s22_all[idx_s], min(2.0 * f0, 12.0e9), max_mag=0.94)
        else:
            if rng.random() < 0.65:
                # 围绕宽带 CG2H40010F 共轭匹配区域 (Re(Zs) ~ 6-30 Ohm, |Gs1| ~ 0.15-0.84) 加密
                rs1 = float(rng.uniform(0.08, 0.84))
                ps1 = float(rng.uniform(-np.pi, np.pi))
            else:
                rs1 = float(np.sqrt(rng.uniform(0.0, 0.86**2)))
                ps1 = float(rng.uniform(-np.pi, np.pi))
            gs1 = rs1 * np.exp(1j * ps1)
            rs2 = float(rng.uniform(0.05, 0.94))
            ps2 = float(rng.uniform(-np.pi, np.pi))
            gs2 = rs2 * np.exp(1j * ps2)

        # 2) 负载反射系数 Gl1, Gl2, Gl3（兼顾宽带 0.5-4.0 GHz 通带谐波重叠与高频 Class-J/AB 终端！）
        if s11_all is not None and (i % 4 == 0):
            idx_l = int(rng.integers(len(s11_all)))
            gl1 = interp_clip(s11_all[idx_l], f0, max_mag=0.86)
            gl2 = interp_clip(s11_all[idx_l], min(2.0 * f0, 12.0e9), max_mag=0.95)
            gl3 = interp_clip(s11_all[idx_l], min(3.0 * f0, 12.0e9), max_mag=0.95)
        else:
            if rng.random() < 0.65:
                # 聚焦 CG2H40010F 0.5-4.0 GHz 宽带最佳负载区 (Ropt ~ 15-35 Ohm + 容/感补偿 -> |Gl1| ~ 0.10-0.80)
                rl1 = float(rng.uniform(0.08, 0.80))
                pl1 = float(rng.uniform(np.deg2rad(60.0), np.deg2rad(260.0)))
            else:
                rl1 = float(np.sqrt(rng.uniform(0.0, 0.84**2)))
                pl1 = float(rng.uniform(-np.pi, np.pi))
            gl1 = rl1 * np.exp(1j * pl1)
            # 关键：当 f0 <= 2.1 GHz 时，2f0 位于 0.5-4.2 GHz 通带内，|Gl2| 重点覆盖 [0.05, 0.85]！
            if f_ghz <= 2.1:
                rl2 = float(rng.uniform(0.05, 0.88))
                rl3 = float(rng.uniform(0.05, 0.92))
            else:
                rl2 = float(rng.uniform(0.15, 0.95))
                rl3 = float(rng.uniform(0.15, 0.95))
            gl2 = rl2 * np.exp(1j * float(rng.uniform(-np.pi, np.pi)))
            gl3 = rl3 * np.exp(1j * float(rng.uniform(-np.pi, np.pi)))

        pts.append((f0, pavs, gs1, gs2, gl1, gl2, gl3))
    return pts


def _fmt(vals):
    return "list(" + ",".join(f"{v:.7g}" for v in vals) + ")"


def _run_chunk(cid: int, pts: list, work_dir: str, pdk_dir: str):
    from keysight.edatoolbox import ads
    from keysight.ads import dataset

    cdir = Path(work_dir) / f"chunk_{cid:02d}"
    cdir.mkdir(parents=True, exist_ok=True)
    n = len(pts)

    f_l = [p[0] for p in pts]
    pav_l = [p[1] for p in pts]
    zs1 = [50.0 * (1.0 + p[2]) / (1.0 - p[2]) for p in pts]
    zs2 = [50.0 * (1.0 + p[3]) / (1.0 - p[3]) for p in pts]
    zs1 = [complex(max(z.real, 2.0), z.imag) for z in zs1]
    zs2 = [complex(max(z.real, 1.5), z.imag) for z in zs2]

    net = f'''; UWB 0.5-4.2 GHz Joint Source-Pull + Load-Pull + Pavs Sweep for CG2H40010F
Options ResourceUsage=yes UseNutmegFormat=no EnableOptim=no
#uselib "CG2H40010F" , "Packaged_lib_CG2H40010F_schematic"
"Packaged_lib_CG2H40010F_schematic":DUT gate drain 0 RTH=8.0 TBASE=25 VDN=28
; 选频 RC-RL 超宽带稳定核心 (10MHz-12GHz min K = 1.253, 4.0 GHz MAG = 14.31 dB!)
R:Rg gin gate R=6.8 Ohm Noise=yes
C:Cg gin gate C=3.9 pF
C:Csh gin n_rc1 C=2.2 nF
R:Rsh n_rc1 n_rc2 R=27 Ohm Noise=yes
L:Lsh n_rc2 0 L=2.7 nH

V_Source:VG vbiasg 0 Type="V_DC" Vdc=-2.637330 V SaveCurrent=1
V_Source:VD vbiasd 0 Type="V_DC" Vdc=28 V SaveCurrent=1
Short:Is_g vbiasg g_choke Mode=0 SaveCurrent=yes
Short:Is_d vbiasd d_choke Mode=0 SaveCurrent=yes
Short:GateFeed g_choke gin Mode=-1
Short:DrainFeed d_choke drain Mode=-1

Short:InputBlock rfin gin Mode=1
Short:OutputBlock drain n_load Mode=1

idx_k = 1
F_list = {_fmt(f_l)}
Pav_list = {_fmt(pav_l)}
Zs1r = {_fmt([z.real for z in zs1])}
Zs1i = {_fmt([z.imag for z in zs1])}
Zs2r = {_fmt([z.real for z in zs2])}
Zs2i = {_fmt([z.imag for z in zs2])}
Gl1r = {_fmt([p[4].real for p in pts])}
Gl1i = {_fmt([p[4].imag for p in pts])}
Gl2r = {_fmt([p[5].real for p in pts])}
Gl2i = {_fmt([p[5].imag for p in pts])}
Gl3r = {_fmt([p[6].real for p in pts])}
Gl3i = {_fmt([p[6].imag for p in pts])}

rf_freq = F_list[idx_k]
Pavs_dBm = Pav_list[idx_k]
z_s1 = Zs1r[idx_k] + j * Zs1i[idx_k]
z_s2 = Zs2r[idx_k] + j * Zs2i[idx_k]
g_l1 = Gl1r[idx_k] + j * Gl1i[idx_k]
g_l2 = Gl2r[idx_k] + j * Gl2i[idx_k]
g_l3 = Gl3r[idx_k] + j * Gl3i[idx_k]

SrcArray = list(50.0, z_s1, z_s2, 50.0, 50.0, 50.0)
LoadArray = list(0.0, g_l1, g_l2, g_l3, 0.0, 0.0)
iharm = int(min(abs(freq) / rf_freq + 1.5, 6))
Z_src_h = SrcArray[iharm]
G_load_h = LoadArray[iharm]

Port:P1 n_src 0 Num=1 Z=Z_src_h P[1]=dbmtow(Pavs_dBm) Freq[1]=rf_freq Noise=yes
Short:I_In n_src rfin Mode=0 SaveCurrent=yes

Short:I_Load n_load vload Mode=0 SaveCurrent=yes
S_Port:S1 vload 0 S[1,1]=G_load_h Z[1]=50

HB:HB1 MaxOrder=5 Freq[1]=rf_freq Order[1]=9 StatusLevel=1 FundOversample=1 Restart=no
ParamSweep:SweepK SimInstanceName[1]="HB1" StatusLevel=1 SweepVar="idx_k" SweepPlan="KPlan"
SweepPlan:KPlan Start=1 Stop={n} Step=1
'''
    name = f"uwb_c{cid:02d}"
    nf = cdir / f"{name}.net"
    lf = cdir / f"{name}.log"
    nf.write_text(net, encoding="utf-8")
    try:
        ads.CircuitSimulator().run_netlist(
            net, output_dir=str(cdir), output_file=str(lf), netlist_file=str(nf),
            dataset_name=name, pdk_dirs=[pdk_dir],
        )
    except Exception:
        tail = lf.read_text(errors="replace")[-2000:] if lf.exists() else ""
        raise RuntimeError(f"chunk {cid} failed:\n{tail}")

    ds_file = next(p for p in (cdir / f"{name}.ds", cdir / f"{name}.net.ds") if p.exists())
    out = []
    with dataset.open(str(ds_file)) as ds:
        bl = next(b for b in ds.values() if b.name.endswith(".HB") and not b.name.startswith("aele_"))
        df = bl.to_dataframe().reset_index()
        dc = df[df["harmindex"] == 0].set_index("idx_k")
        h1 = df[df["harmindex"] == 1].set_index("idx_k")

        for k in range(1, n + 1):
            if k not in h1.index or k not in dc.index:
                continue
            r1 = h1.loc[k]
            r0 = dc.loc[k]
            v_l, i_l = complex(r1["vload"]), complex(r1["I_Load.i"])
            v_i, i_i = complex(r1["rfin"]), complex(r1["I_In.i"])
            pdel_w = float(0.5 * np.real(v_l * np.conj(i_l)))
            pin_w = float(0.5 * np.real(v_i * np.conj(i_i)))
            pdc_w = float(np.real(complex(r0["vbiasd"]) * complex(r0["Is_d.i"]) + complex(r0["vbiasg"]) * complex(r0["Is_g.i"])))
            if not (np.isfinite(pdel_w) and np.isfinite(pin_w) and np.isfinite(pdc_w)) or pdc_w <= 0.3 or pdel_w <= 1e-4 or pin_w <= 1e-6:
                continue
            if abs(i_i) < 1e-9:
                continue
            z_in = v_i / i_i
            g_in = (z_in - 50.0) / (z_in + 50.0)
            if not (np.isfinite(g_in.real) and np.isfinite(g_in.imag)) or abs(g_in) > 1.05:
                continue
            f0, pavs, gs1, gs2, gl1, gl2, gl3 = pts[k - 1]
            gs1_eff = (zs1[k - 1] - 50.0) / (zs1[k - 1] + 50.0)
            gs2_eff = (zs2[k - 1] - 50.0) / (zs2[k - 1] + 50.0)
            pavs_w = 10.0 ** ((pavs - 30.0) / 10.0)
            pdel_dbm = float(10.0 * np.log10(pdel_w) + 30.0)
            out.append({
                "Freq_Hz": f0,
                "Pavs_dBm": pavs,
                "Gs1_re": gs1_eff.real,
                "Gs1_im": gs1_eff.imag,
                "Gs2_re": gs2_eff.real,
                "Gs2_im": gs2_eff.imag,
                "Gl1_re": gl1.real,
                "Gl1_im": gl1.imag,
                "Gl2_re": gl2.real,
                "Gl2_im": gl2.imag,
                "Gl3_re": gl3.real,
                "Gl3_im": gl3.imag,
                "Pdel_dBm": pdel_dbm,
                "Pdc_W": pdc_w,
                "Pin_W": pin_w,
                "Gin_re": g_in.real,
                "Gin_im": g_in.imag,
                "PAE_in": float(100.0 * (pdel_w - pin_w) / pdc_w),
                "PAE_avs": float(100.0 * (pdel_w - pavs_w) / pdc_w),
                "Gain_T_dB": float(pdel_dbm - pavs),
            })
    return cid, out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=16000)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=250)
    parser.add_argument("--pdk-dir", type=Path, default=DEFAULT_PDK_DIR)
    parser.add_argument("--out-csv", type=Path, default=HERE / "uwb_0p5_4g" / "uwb_0p5_4g_hb_points.csv")
    parser.add_argument("--seed", type=int, default=202640)
    args = parser.parse_args()

    em_paths = [
        HERE / "colab_bundle" / "colab_dataset.npz",
        PIXELS_ROOT / "al_round1" / "colab_bundle" / "al_round1_dataset.npz",
        PIXELS_ROOT / "al_round2_dual" / "colab_bundle" / "al_round2_dual_dataset.npz",
        PIXELS_ROOT / "al_round3_ring" / "al_round3_ring_dataset.npz",
    ]
    pts = _sample_uwb_pa_points(args.count, args.seed, em_paths)
    chunks = [pts[i:i + args.chunk_size] for i in range(0, len(pts), args.chunk_size)]
    work_dir = args.out_csv.parent / "_sim_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"[UWB 0.5-4.2G HB] 启动 {len(chunks)} 分块 (共 {len(pts)} 点, {args.jobs} 进程并行)...", flush=True)
    all_rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futs = {pool.submit(_run_chunk, cid, ch, str(work_dir), str(args.pdk_dir)): cid for cid, ch in enumerate(chunks)}
        for fut in as_completed(futs):
            cid, rows = fut.result()
            all_rows.extend(rows)
            if len(all_rows) % 2000 < args.chunk_size or cid == len(chunks) - 1:
                print(f"  chunk_{cid:02d}: +{len(rows)} 有效点 (累计 {len(all_rows)}/{len(pts)}, {time.time()-t0:.1f}s)", flush=True)

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"[Done] 已保存 {len(all_rows)} 组 0.5-4.2 GHz 超宽带二端口 HB 点 -> {args.out_csv} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
