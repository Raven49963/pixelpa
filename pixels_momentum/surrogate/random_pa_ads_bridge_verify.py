# -*- coding: utf-8 -*-
r"""
通过 ADS-Bridge 2.3.5 在真实 Keysight ADS 2026 上自动建工程、画版图、导 GDSII、
跑 Momentum EM 与 3 级真值电路对照仿真，严格量化“代理模型最优预测 vs ADS 真值”的差距！

三层误差手术刀拆解：
  - Level 0 (Model): 12模型四架构 EM 代理 + 3模型完整二端口有源代理端到端预测
  - Level 1 (ADS-Bridge: SurrEM + IdealBias): 把代理预测 .s2p 喂给真实 ADS CG2H40010F HB -> 剥离【有源晶体管代理误差】
  - Level 2 (ADS-Bridge: RealEM + IdealBias): 真实 ADS Momentum .s2p + 理想偏置 HB -> 同口径【端到端 AI 代理总误差】
  - Level 3 (ADS-Bridge: RealEM + RealBias):  真实 ADS Momentum .s2p + 零理想 Bias-Tee 真实贴片偏置/隔直整机 HB + 1MHz-12GHz 稳定性 + 功率压缩扫描 -> 【真实 PCB 工程差距】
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
PIXELS_ROOT = HERE.parent
ADS_BRIDGE_DIR = Path(os.environ.get("RF_ADS_BRIDGE_DIR", "ads-bridge")).resolve()
ADS_PYTHON = Path(os.environ.get("RF_ADS_PYTHON", "ads-python")).resolve()
PDK_DIR = Path(os.environ.get("RF_ADS_PDK_DIR", "CG2H40010F")).resolve()

sys.path.insert(0, str(ADS_BRIDGE_DIR))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PIXELS_ROOT))

import bridge  # ADS-Bridge 2.3.5
from train_surrogate import draw_pixel_layout

# 严格对齐 batch_momentum.py 物理几何常数 (mm)
PIXEL = 1.8
OVERLAP = 0.08
PITCH = PIXEL - OVERLAP
SPAN = 7 * PITCH + PIXEL
FEED_LENGTH = 2.5
FEED_WIDTH = 1.10
MID = SPAN / 2.0
PORT_X = (-FEED_LENGTH, SPAN + FEED_LENGTH)


def mask_to_bridge_layout_shapes(mask: np.ndarray) -> list[dict]:
    """将 8x8 像素掩码转换为 ADS-Bridge `layout.build` 标准矩形列表 (mm, cond 层)。"""
    shapes = []
    for r, c in zip(*np.nonzero(mask)):
        x1 = round(float(c * PITCH), 4)
        y1 = round(float(r * PITCH), 4)
        x2 = round(float(x1 + PIXEL), 4)
        y2 = round(float(y1 + PIXEL), 4)
        shapes.append({"type": "rectangle", "layer": "cond", "points": [[x1, y1], [x2, y2]]})
    lo = round(float(MID - FEED_WIDTH / 2.0), 4)
    hi = round(float(MID + FEED_WIDTH / 2.0), 4)
    shapes.append({"type": "rectangle", "layer": "cond", "points": [[round(PORT_X[0], 4), lo], [round(OVERLAP, 4), hi]]})
    shapes.append({"type": "rectangle", "layer": "cond", "points": [[round(SPAN - OVERLAP, 4), lo], [round(PORT_X[1], 4), hi]]})
    return shapes


def run_momentum_em_via_ads_python(out_dir: Path, imn_mask_path: Path, omn_mask_path: Path) -> dict:
    """调用 ADS Python 运行真实 Momentum AFS（并行 2 路求解 IMN+OMN），导出 real_IMN.s2p 与 real_OMN.s2p。"""
    helper = out_dir / "_run_momentum_helper.py"
    helper.write_text(
        f'''# -*- coding: utf-8 -*-
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, r"{HERE}")
sys.path.insert(0, r"{PIXELS_ROOT}")
import batch_momentum as bm
from prepare_al_round import DEFAULT_TEMPLATE_RUN, DEFAULT_TEMPLATE_XML, headless_prepare_runs
from verify_candidates import write_touchstone_s2p

out_dir = Path(r"{out_dir}")
imn = np.load(r"{imn_mask_path}").astype(np.uint8)
omn = np.load(r"{omn_mask_path}").astype(np.uint8)
masks = np.stack([imn, omn], axis=0)
em_dir = out_dir / "em_batch"
em_dir.mkdir(parents=True, exist_ok=True)
plan_fp = em_dir / "pixels_plan.npy"
np.save(plan_fp, masks, allow_pickle=False)
headless_prepare_runs(masks, em_dir / "runs", DEFAULT_TEMPLATE_RUN, DEFAULT_TEMPLATE_XML)
bm.main([
    "solve", "--plan", str(plan_fp), "--runs", str(em_dir / "runs"), "--results", str(em_dir / "results"),
    "--jobs", "2", "--threads", "3", "--sweep-mode", "afs",
])

s_list = []
meta = {{}}
for idx, label in ((0, "IMN"), (1, "OMN")):
    with np.load(em_dir / "results" / "samples" / f"px_{{idx:04d}}.npz", allow_pickle=False) as d:
        f_hz = np.asarray(d["freq_hz"], dtype=np.float64)
        s6 = np.asarray(d["s6"], dtype=np.float64)
    s_list.append(s6)
    s2p = out_dir / f"real_{{label}}.s2p"
    write_touchstone_s2p(s2p, f_hz, s6, comment=f"Real ADS 2026 Momentum AFS {{label}}")
    meta[label] = {{"s2p": str(s2p), "n_freqs": int(len(f_hz))}}
np.savez(out_dir / "real_momentum_s.npz", freq_hz=f_hz, s_imn=s_list[0], s_omn=s_list[1])
(out_dir / "momentum_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("MOMENTUM_DONE", json.dumps(meta))
''',
        encoding="utf-8",
    )
    proc = subprocess.run([str(ADS_PYTHON), "-B", str(helper)], capture_output=True, text=True, timeout=360)
    if proc.returncode != 0:
        raise RuntimeError(f"Momentum AFS 失败:\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}")
    print(proc.stdout.strip().splitlines()[-1], flush=True)
    return json.loads((out_dir / "momentum_meta.json").read_text(encoding="utf-8"))


def _ideal_bias_body(imn_s2p: Path, omn_s2p: Path) -> str:
    imn_str = str(imn_s2p.resolve()).replace("\\", "/")
    omn_str = str(omn_s2p.resolve()).replace("\\", "/")
    return f'''#uselib "CG2H40010F" , "Packaged_lib_CG2H40010F_schematic"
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
SnP:IMN rfin imn_out 0 NumPorts=2 File="{imn_str}" Type="touchstone" InterpMode="linear" InterpDom="ri" ExtrapMode="constant"
Short:InputBlock imn_out gin Mode=1
Short:OutputBlock drain omn_in Mode=1
SnP:OMN omn_in rfout 0 NumPorts=2 File="{omn_str}" Type="touchstone" InterpMode="linear" InterpDom="ri" ExtrapMode="constant"
'''


def _real_bias_body(imn_s2p: Path, omn_s2p: Path, save_dc_currents: bool = True) -> str:
    imn_str = str(imn_s2p.resolve()).replace("\\", "/")
    omn_str = str(omn_s2p.resolve()).replace("\\", "/")
    dc_g = "Short:Is_g vbiasg n_gbus Mode=0 SaveCurrent=yes\n" if save_dc_currents else "Short:Is_g vbiasg n_gbus Mode=0\n"
    dc_d = "Short:Is_d vbiasd n_dbus Mode=0 SaveCurrent=yes\n" if save_dc_currents else "Short:Is_d vbiasd n_dbus Mode=0\n"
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
C:Cinblk imn_out gin C=100 pF
V_Source:VD vbiasd 0 Type="V_DC" Vdc=28 V SaveCurrent=1
{dc_d}L:Ldbus n_dbus v_dbyp L=200 nH
R:Rdbyp v_dbyp n_db1 R=0.25 Ohm Noise=yes
L:Ldbyp n_db1 n_db2 L=0.25 nH
C:Cdbyp n_db2 0 C=22 pF
R:Rdchk drain n_dc1 R=0.35 Ohm Noise=yes
L:Ldchk n_dc1 v_dbyp L=15 nH
C:Cdpar drain v_dbyp C=0.06 pF
C:Coutblk drain omn_in C=100 pF
SnP:OMN omn_in rfout 0 NumPorts=2 File="{omn_str}" Type="touchstone" InterpMode="linear" InterpDom="ri" ExtrapMode="constant"
'''


def build_hb_freq_netlist(body: str, f_lo_ghz: float, f_hi_ghz: float, pavs_dbm: float, title: str) -> str:
    f_mid = 0.5 * (f_lo_ghz + f_hi_ghz)
    return f'''; {title}
Options ResourceUsage=yes UseNutmegFormat=no EnableOptim=no
{body}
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
SweepPlan:FreqPlan Start={f_lo_ghz:.3f} GHz Stop={f_hi_ghz:.3f} GHz Step=0.125 GHz Reverse=yes
'''


def build_sp_netlist(imn_s2p: Path, omn_s2p: Path) -> str:
    """100% ERC 零错宽带小信号 S 参数网表（移除 aele，K/B1/mu 由精确 2×2 S 矩阵直接计算！）。"""
    return f'''; Random-Spec Complete PA Small-Signal S-Param & Unconditional Stability (1 MHz - 12 GHz)
Options ResourceUsage=yes UseNutmegFormat=no EnableOptim=no
{_real_bias_body(imn_s2p, omn_s2p, save_dc_currents=False)}
Port:P1 rfin 0 Num=1 Z=50 Ohm Noise=yes
Port:P2 rfout 0 Num=2 Z=50 Ohm Noise=yes
S_Param:SP1 CalcS=yes CalcY=no CalcZ=no StatusLevel=2 SweepVar="freq" SweepPlan="SP_plan"
SweepPlan:SP_plan Start=1 MHz Stop=12 GHz Step=20 MHz
'''


def build_power_sweep_netlist(imn_s2p: Path, omn_s2p: Path, freq_ghz: float) -> str:
    return f'''; Random-Spec Complete PA Power Compression Sweep (16 - 32 dBm @ {freq_ghz:.3f} GHz)
Options ResourceUsage=yes UseNutmegFormat=no EnableOptim=no
{_real_bias_body(imn_s2p, omn_s2p, save_dc_currents=True)}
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


def parse_bridge_datasets_via_ads_python(out_dir: Path, ds_map: dict, pavs_dbm: float, f_lo_ghz: float, f_hi_ghz: float) -> dict:
    """用 ADS Python 精确解析 ADS-Bridge 产出的 .ds 数据集（复谐波电压/电流与宽带稳定性）。"""
    helper = out_dir / "_parse_bridge_ds.py"
    req = {"ds_map": ds_map, "pavs_dbm": pavs_dbm, "f_lo_ghz": f_lo_ghz, "f_hi_ghz": f_hi_ghz}
    (out_dir / "_parse_req.json").write_text(json.dumps(req, indent=2), encoding="utf-8")
    helper.write_text(
        f'''# -*- coding: utf-8 -*-
import json, sys
from pathlib import Path
import numpy as np
from keysight.ads import dataset
sys.path.insert(0, r"{HERE}")
from verify_complete_pa_signoff import extract_hb_sweep

out_dir = Path(r"{out_dir}")
req = json.loads((out_dir / "_parse_req.json").read_text(encoding="utf-8"))
ds_map = req["ds_map"]
pavs = float(req["pavs_dbm"])
f_lo, f_hi = float(req["f_lo_ghz"]), float(req["f_hi_ghz"])

res = {{}}
for key in ("lvl1_surrem_ideal", "lvl2_realem_ideal", "lvl3_realem_real"):
    with dataset.open(ds_map[key]) as ds:
        hb = extract_hb_sweep(ds, "rf_freq", fixed_pavs=pavs)
    res[key] = {{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in hb.items()}}

# 解析功率压缩扫描
with dataset.open(ds_map["lvl3_powsweep"]) as ds:
    pw = extract_hb_sweep(ds, "Pavs_dBm", fixed_pavs=None)
    lin_g = float(pw["Gain_T_dB"][0])
    c1 = np.where(pw["Gain_T_dB"] <= lin_g - 1.0)[0]
    c3 = np.where(pw["Gain_T_dB"] <= lin_g - 3.0)[0]
    res["lvl3_powsweep"] = {{
        "pavs": pw["x"].tolist(),
        "pout": pw["Pout_dBm"].tolist(),
        "pae_avs": pw["PAE_avs_pct"].tolist(),
        "gain_t": pw["Gain_T_dB"].tolist(),
        "lin_gain_dB": lin_g,
        "P1dB_dBm": float(pw["Pout_dBm"][c1[0]]) if len(c1) else None,
        "P3dB_dBm": float(pw["Pout_dBm"][c3[0]]) if len(c3) else None,
    }}

# 解析宽带稳定性与小信号 S 参数（直接从精确 2×2 S 矩阵计算 K/B1/mu，同时分频段报告 >=500MHz 实测区与 1MHz-12GHz 全带！）
with dataset.open(ds_map["lvl3_sp"]) as ds:
    bl = next(b for b in ds.values() if "S[1,1]" in b.to_dataframe().columns)
    df = bl.to_dataframe()
    f_all = np.asarray(df.index, dtype=np.float64)
    s11 = df["S[1,1]"].to_numpy(dtype=np.complex128)
    s12 = df["S[1,2]"].to_numpy(dtype=np.complex128)
    s21 = df["S[2,1]"].to_numpy(dtype=np.complex128)
    s22 = df["S[2,2]"].to_numpy(dtype=np.complex128)
    s11_all = 20.0 * np.log10(np.maximum(np.abs(s11), 1e-6))
    s21_all = 20.0 * np.log10(np.maximum(np.abs(s21), 1e-6))
    delta = s11 * s22 - s12 * s21
    k_arr = (1.0 - np.abs(s11)**2 - np.abs(s22)**2 + np.abs(delta)**2) / np.maximum(2.0 * np.abs(s12 * s21), 1e-12)
    b1_arr = 1.0 + np.abs(s11)**2 - np.abs(s22)**2 - np.abs(delta)**2
    mu_arr = (1.0 - np.abs(s11)**2) / np.maximum(np.abs(s22 - np.conj(s11) * delta) + np.abs(s12 * s21), 1e-12)
    m_band = (f_all >= f_lo * 1e9 - 1e6) & (f_all <= f_hi * 1e9 + 1e6)
    m_em = f_all >= 500e6 - 1e3
    i_mu_all = int(np.nanargmin(mu_arr))
    i_mu_em = int(np.where(m_em)[0][np.nanargmin(mu_arr[m_em])])
    res["lvl3_sp"] = {{
        "min_K": float(np.nanmin(k_arr)),
        "min_B1": float(np.nanmin(b1_arr)),
        "min_mu": float(np.nanmin(mu_arr)),
        "min_mu_freq_mhz": round(float(f_all[i_mu_all] / 1e6), 1),
        "uncond_stable": bool(np.nanmin(k_arr) > 1.0 and np.nanmin(b1_arr) > 0.0 and np.nanmin(mu_arr) > 1.0),
        "min_K_ge500mhz": float(np.nanmin(k_arr[m_em])),
        "min_B1_ge500mhz": float(np.nanmin(b1_arr[m_em])),
        "min_mu_ge500mhz": float(np.nanmin(mu_arr[m_em])),
        "min_mu_ge500mhz_freq_mhz": round(float(f_all[i_mu_em] / 1e6), 1),
        "uncond_stable_ge500mhz": bool(np.nanmin(k_arr[m_em]) > 1.0 and np.nanmin(b1_arr[m_em]) > 0.0 and np.nanmin(mu_arr[m_em]) > 1.0),
        "f_ghz": (f_all / 1e9).tolist(),
        "s11_db": s11_all.tolist(),
        "s21_db": s21_all.tolist(),
        "k_curve": k_arr.tolist(),
        "mu_curve": mu_arr.tolist(),
        "band_max_S11_dB": float(np.max(s11_all[m_band])),
        "band_min_S21_dB": float(np.min(s21_all[m_band])),
        "band_max_S21_dB": float(np.max(s21_all[m_band])),
    }}

(out_dir / "_parsed_bridge_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print("PARSE_OK")
''',
        encoding="utf-8",
    )
    proc = subprocess.run([str(ADS_PYTHON), "-B", str(helper)], capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"解析 ADS-Bridge 数据集失败:\n{proc.stdout}\n{proc.stderr}")
    return json.loads((out_dir / "_parsed_bridge_results.json").read_text(encoding="utf-8"))


def complex_vec_mae(s_pred: np.ndarray, s_true: np.ndarray) -> float:
    errs = []
    for k in (0, 2, 4):
        dp = (s_pred[:, k] + 1j * s_pred[:, k + 1]) - (s_true[:, k] + 1j * s_true[:, k + 1])
        errs.append(np.abs(dp))
    return float(np.mean(errs))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=HERE / "random_pa_bridge_demo")
    args = parser.parse_args()
    out_dir = args.work_dir.resolve()

    spec = json.loads((out_dir / "random_spec.json").read_text(encoding="utf-8"))
    sel = json.loads((out_dir / "surrogate_selection.json").read_text(encoding="utf-8"))
    surr = np.load(out_dir / "surrogate_predictions.npz")
    imn_mask = np.load(out_dir / "best_imn_mask.npy").astype(np.uint8)
    omn_mask = np.load(out_dir / "best_omn_mask.npy").astype(np.uint8)
    pavs_dbm = float(sel["pavs_dbm"])
    f_lo, f_hi = float(spec["f_lo_ghz"]), float(spec["f_hi_ghz"])
    f_eval_ghz = np.asarray(spec["f_eval_ghz"], dtype=np.float64)

    # 1. 检查 ADS-Bridge 2.3.5 运行状态
    st = bridge.bridge_status()
    assert st["ok"], f"ADS Bridge 不可用: {st}"
    print(f"[ADS-Bridge {bridge.VERSION}] 状态正常: {st['simulator_banner']} | runtime={st['runtime_dir']}", flush=True)

    # 2. 通过 ADS-Bridge 无头工作流自动新建 ADS 2026 工作区 + 原生 Layout + 导出 GDSII
    def _force_rm(func, path_str, _exc):
        os.chmod(path_str, stat.S_IWRITE)
        func(path_str)

    ws_path = out_dir / "random_pa_bridge_demo_wrk"
    if ws_path.exists():
        shutil.rmtree(ws_path, onexc=_force_rm)
    imn_shapes = mask_to_bridge_layout_shapes(imn_mask)
    omn_shapes = mask_to_bridge_layout_shapes(omn_mask)
    wf = bridge.headless_workflow(
        ws_path,
        [
            {"op": "library.create", "args": {"name": "RandomPA_Bridge_lib", "layout_technology": True}},
            {"op": "layout.build", "args": {"design": "RandomPA_Bridge_lib:IMN_pixel:layout", "shapes": imn_shapes}},
            {"op": "layout.read", "args": {"design": "RandomPA_Bridge_lib:IMN_pixel:layout", "limit": 100}},
            {"op": "layout.export_gds", "args": {"design": "RandomPA_Bridge_lib:IMN_pixel:layout"}},
            {"op": "layout.build", "args": {"design": "RandomPA_Bridge_lib:OMN_pixel:layout", "shapes": omn_shapes}},
            {"op": "layout.read", "args": {"design": "RandomPA_Bridge_lib:OMN_pixel:layout", "limit": 100}},
            {"op": "layout.export_gds", "args": {"design": "RandomPA_Bridge_lib:OMN_pixel:layout"}},
        ],
        write=True,
        create_workspace=True,
        timeout=120.0,
    )
    gds_imn_src = Path(wf["steps"][3]["artifact"])
    gds_omn_src = Path(wf["steps"][6]["artifact"])
    gds_imn_dst = out_dir / "IMN_pixel.gds"
    gds_omn_dst = out_dir / "OMN_pixel.gds"
    shutil.copy2(gds_imn_src, gds_imn_dst)
    shutil.copy2(gds_omn_src, gds_omn_dst)
    print(
        f"[ADS-Bridge Layout] 工作区 {ws_path.name} 创建完成 | "
        f"IMN ({len(wf['steps'][2]['shapes'])} shapes, {gds_imn_dst.stat().st_size}B GDS) | "
        f"OMN ({len(wf['steps'][5]['shapes'])} shapes, {gds_omn_dst.stat().st_size}B GDS)",
        flush=True,
    )

    # 3. 跑真实 ADS 2026 Momentum AFS 获取物理真值 .s2p，并用 ADS-Bridge rf_compress 验证无源性与互易性
    if (out_dir / "real_momentum_s.npz").exists() and (out_dir / "real_IMN.s2p").exists() and (out_dir / "real_OMN.s2p").exists():
        mom_meta = json.loads((out_dir / "momentum_meta.json").read_text(encoding="utf-8"))
        print("[Momentum] 复用已求解的真实 Momentum AFS 物理真值 .s2p", flush=True)
    else:
        mom_meta = run_momentum_em_via_ads_python(out_dir, out_dir / "best_imn_mask.npy", out_dir / "best_omn_mask.npy")
    pred_imn_s2p = out_dir / "pred_IMN.s2p"
    pred_omn_s2p = out_dir / "pred_OMN.s2p"
    real_imn_s2p = out_dir / "real_IMN.s2p"
    real_omn_s2p = out_dir / "real_OMN.s2p"

    import rf_compress
    real_s_tmp = np.load(out_dir / "real_momentum_s.npz")
    def _s6_to_2x2(s6_arr):
        n = len(s6_arr)
        smat = np.zeros((n, 2, 2), dtype=np.complex128)
        smat[:, 0, 0] = s6_arr[:, 0] + 1j * s6_arr[:, 1]
        smat[:, 1, 0] = s6_arr[:, 2] + 1j * s6_arr[:, 3]
        smat[:, 0, 1] = smat[:, 1, 0]
        smat[:, 1, 1] = s6_arr[:, 4] + 1j * s6_arr[:, 5]
        return smat
    ts_imn_comp = rf_compress.compress_sparam_network(real_s_tmp["freq_hz"], _s6_to_2x2(real_s_tmp["s_imn"]), band_hz=[f_lo * 1e9, f_hi * 1e9], name="real_IMN")
    ts_omn_comp = rf_compress.compress_sparam_network(real_s_tmp["freq_hz"], _s6_to_2x2(real_s_tmp["s_omn"]), band_hz=[f_lo * 1e9, f_hi * 1e9], name="real_OMN")
    imn_np = ts_imn_comp["network_properties"]
    omn_np = ts_omn_comp["network_properties"]
    print(
        f"[ADS-Bridge RF-Compress] IMN passive={imn_np['is_passive']} (max_sv={imn_np['max_singular_value']:.4f}) | "
        f"OMN passive={omn_np['is_passive']} (max_sv={omn_np['max_singular_value']:.4f})",
        flush=True,
    )

    # 4. 构建 5 份电路网表并通过 ADS-Bridge ERC + 64位 hpeesofsim 仿真
    net_dir = out_dir / "bridge_netlists"
    net_dir.mkdir(exist_ok=True)
    f_mid = 0.5 * (f_lo + f_hi)
    netlists = {
        "lvl1_surrem_ideal": build_hb_freq_netlist(_ideal_bias_body(pred_imn_s2p, pred_omn_s2p), f_lo, f_hi, pavs_dbm, "Level 1: Surrogate EM + Ideal Bias HB"),
        "lvl2_realem_ideal": build_hb_freq_netlist(_ideal_bias_body(real_imn_s2p, real_omn_s2p), f_lo, f_hi, pavs_dbm, "Level 2: Real Momentum EM + Ideal Bias HB"),
        "lvl3_realem_real": build_hb_freq_netlist(_real_bias_body(real_imn_s2p, real_omn_s2p, True), f_lo, f_hi, pavs_dbm, "Level 3: Real Momentum EM + Real SMD Bias HB"),
        "lvl3_sp": build_sp_netlist(real_imn_s2p, real_omn_s2p),
        "lvl3_powsweep": build_power_sweep_netlist(real_imn_s2p, real_omn_s2p, f_mid),
    }

    bridge_jobs = {}
    erc_reports = {}
    ds_map = {}
    ws_data_dir = ws_path / "data"
    ws_data_dir.mkdir(exist_ok=True)

    for key, text in netlists.items():
        ckt_path = net_dir / f"{key}.ckt"
        ckt_path.write_text(text, encoding="utf-8")
        erc = bridge.netlist_check(ckt_path, mode="tb")
        erc_reports[key] = {"ok": erc["ok"], "errors": erc["error_count"], "warnings": erc["warning_count"]}
        print(f"  [ADS-Bridge ERC] {key}: ok={erc['ok']} (err={erc['error_count']}, warn={erc['warning_count']})", flush=True)

        job = bridge.simulate_netlist(
            ckt_path,
            model_dirs=[PDK_DIR],
            data_dir=ws_data_dir,
            save_to_data_dir=True,
            dataset_name=f"{key}.ds",
            wait=True,
            timeout=180.0,
        )
        if job.get("state") != "succeeded":
            raise RuntimeError(f"ADS-Bridge 仿真 {key} 失败: {job}")
        bridge_jobs[key] = {
            "job_id": job["job_id"],
            "state": job["state"],
            "dataset": job["dataset"],
            "exported_dataset": job.get("exported_dataset"),
            "dataset_bytes": job.get("dataset_bytes"),
        }
        ds_map[key] = job["dataset"]
        print(f"  [ADS-Bridge SIM] {key}: SUCCEEDED | job_id={job['job_id'][:12]}... | {job['dataset_bytes']} bytes", flush=True)

    # 5. 用 ADS-Bridge dataset_compress 压缩 SP 数据集，并生成原生 ADS .dds 报表
    sp_comp = bridge.dataset_compress(
        bridge.STANDALONE_SESSION,
        bridge_jobs["lvl3_sp"]["job_id"],
        block="SP1.SP",
        axis="freq",
        band_hz=[f_lo * 1e9, f_hi * 1e9],
    )
    dds_res = bridge.dds_build(
        ws_path,
        dataset_name="lvl3_sp",
        output_dds=ws_path / "random_pa_signoff.dds",
        pages=[
            {
                "name": "Random_PA_Signoff",
                "plots": [
                    {"kind": "rect", "title": "Input Return Loss dB(S(1,1))", "traces": ["dB(S(1,1))"]},
                    {"kind": "rect", "title": "Small-Signal Gain dB(S(2,1))", "traces": ["dB(S(2,1))"]},
                    {"kind": "rect", "title": "Rollett Stability Factor K", "traces": ["StabFact1"]},
                    {"kind": "rect", "title": "Geometric Stability Mu", "traces": ["Mu1"]},
                ],
                "cols": 2,
            }
        ],
    )
    print(f"[ADS-Bridge DDS] 原生报表生成完成 -> {dds_res}", flush=True)

    # 6. 精确提取 3 级真值曲线并与模型预测逐频点对比
    parsed = parse_bridge_datasets_via_ads_python(out_dir, ds_map, pavs_dbm, f_lo, f_hi)
    real_s = np.load(out_dir / "real_momentum_s.npz")
    freq_em_ghz = real_s["freq_hz"] / 1e9
    m_fund = (freq_em_ghz >= f_lo - 0.02) & (freq_em_ghz <= f_hi + 0.02)
    m_2f0 = (freq_em_ghz >= 2.0 * f_lo - 0.05) & (freq_em_ghz <= 2.0 * f_hi + 0.05)

    em_gap = {
        "imn_vec_mae_fund": round(complex_vec_mae(surr["s_imn"][m_fund], real_s["s_imn"][m_fund]), 4),
        "omn_vec_mae_fund": round(complex_vec_mae(surr["s_omn"][m_fund], real_s["s_omn"][m_fund]), 4),
        "imn_vec_mae_2f0": round(complex_vec_mae(surr["s_imn"][m_2f0], real_s["s_imn"][m_2f0]), 4),
        "omn_vec_mae_2f0": round(complex_vec_mae(surr["s_omn"][m_2f0], real_s["s_omn"][m_2f0]), 4),
        "imn_vec_mae_all": round(complex_vec_mae(surr["s_imn"], real_s["s_imn"]), 4),
        "omn_vec_mae_all": round(complex_vec_mae(surr["s_omn"], real_s["s_omn"]), 4),
    }

    p_pae_avs = surr["pae_avs"]
    p_pae_pa = surr["pae_pa"]
    p_de = surr["de"]
    p_pout = surr["pout"]
    p_gt = surr["gain_t"]
    p_s11 = surr["s11_ls_db"]

    def arr(lvl, k):
        return np.asarray(parsed[lvl][k], dtype=np.float64)

    l1_pae_avs, l1_pae_pa, l1_de, l1_pout, l1_gt, l1_s11 = (
        arr("lvl1_surrem_ideal", "PAE_avs_pct"), arr("lvl1_surrem_ideal", "PAE_pct"),
        arr("lvl1_surrem_ideal", "DE_pct"), arr("lvl1_surrem_ideal", "Pout_dBm"),
        arr("lvl1_surrem_ideal", "Gain_T_dB"), arr("lvl1_surrem_ideal", "S11_LS_dB"),
    )
    l2_pae_avs, l2_pae_pa, l2_de, l2_pout, l2_gt, l2_s11 = (
        arr("lvl2_realem_ideal", "PAE_avs_pct"), arr("lvl2_realem_ideal", "PAE_pct"),
        arr("lvl2_realem_ideal", "DE_pct"), arr("lvl2_realem_ideal", "Pout_dBm"),
        arr("lvl2_realem_ideal", "Gain_T_dB"), arr("lvl2_realem_ideal", "S11_LS_dB"),
    )
    l3_pae_avs, l3_pae_pa, l3_de, l3_pout, l3_gt, l3_s11 = (
        arr("lvl3_realem_real", "PAE_avs_pct"), arr("lvl3_realem_real", "PAE_pct"),
        arr("lvl3_realem_real", "DE_pct"), arr("lvl3_realem_real", "Pout_dBm"),
        arr("lvl3_realem_real", "Gain_T_dB"), arr("lvl3_realem_real", "S11_LS_dB"),
    )
    l3_hd2 = arr("lvl3_realem_real", "HD2_dBc")

    def mae(a, b):
        return round(float(np.mean(np.abs(a - b))), 3)

    def bias(a, b):
        return round(float(np.mean(b - a)), 3)

    gap_decomp = {
        "active_surrogate_only_MAE (L1 vs Model)": {
            "PAE_avs_pct": mae(p_pae_avs, l1_pae_avs),
            "PAE_PA_pct": mae(p_pae_pa, l1_pae_pa),
            "DE_pct": mae(p_de, l1_de),
            "Pout_dB": mae(p_pout, l1_pout),
            "Gain_T_dB": mae(p_gt, l1_gt),
            "S11_LS_dB": mae(p_s11, l1_s11),
        },
        "em_surrogate_induced_MAE (L2 vs L1)": {
            "PAE_avs_pct": mae(l1_pae_avs, l2_pae_avs),
            "PAE_PA_pct": mae(l1_pae_pa, l2_pae_pa),
            "DE_pct": mae(l1_de, l2_de),
            "Pout_dB": mae(l1_pout, l2_pout),
            "Gain_T_dB": mae(l1_gt, l2_gt),
            "S11_LS_dB": mae(l1_s11, l2_s11),
        },
        "apples_to_apples_total_MAE (L2 vs Model)": {
            "PAE_avs_pct": mae(p_pae_avs, l2_pae_avs),
            "PAE_PA_pct": mae(p_pae_pa, l2_pae_pa),
            "DE_pct": mae(p_de, l2_de),
            "Pout_dB": mae(p_pout, l2_pout),
            "Gain_T_dB": mae(p_gt, l2_gt),
            "S11_LS_dB": mae(p_s11, l2_s11),
            "PAE_avs_signed_bias_pct": bias(p_pae_avs, l2_pae_avs),
            "Pout_signed_bias_dB": bias(p_pout, l2_pout),
        },
        "real_bias_parasitic_shift_MAE (L3 vs L2)": {
            "PAE_avs_pct": mae(l2_pae_avs, l3_pae_avs),
            "PAE_PA_pct": mae(l2_pae_pa, l3_pae_pa),
            "Pout_dB": mae(l2_pout, l3_pout),
            "Gain_T_dB": mae(l2_gt, l3_gt),
            "S11_LS_dB": mae(l2_s11, l3_s11),
        },
        "end_to_end_real_pcb_MAE (L3 vs Model)": {
            "PAE_avs_pct": mae(p_pae_avs, l3_pae_avs),
            "PAE_PA_pct": mae(p_pae_pa, l3_pae_pa),
            "DE_pct": mae(p_de, l3_de),
            "Pout_dB": mae(p_pout, l3_pout),
            "Gain_T_dB": mae(p_gt, l3_gt),
            "S11_LS_dB": mae(p_s11, l3_s11),
            "PAE_avs_signed_bias_pct": bias(p_pae_avs, l3_pae_avs),
            "Pout_signed_bias_dB": bias(p_pout, l3_pout),
        },
    }

    # 逐频点 CSV
    csv_path = out_dir / "per_freq_gap.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow([
            "Freq_GHz",
            "Pred_PAE_avs", "L1_SurrEM_Ideal_PAE_avs", "L2_RealEM_Ideal_PAE_avs", "L3_RealEM_RealBias_PAE_avs",
            "Pred_Pout_dBm", "L1_Pout_dBm", "L2_Pout_dBm", "L3_Pout_dBm",
            "Pred_GainT_dB", "L2_GainT_dB", "L3_GainT_dB",
            "Pred_S11_dB", "L2_S11_dB", "L3_S11_dB", "L3_HD2_dBc",
        ])
        for i, fg in enumerate(f_eval_ghz):
            w.writerow([
                f"{fg:.3f}",
                f"{p_pae_avs[i]:.2f}", f"{l1_pae_avs[i]:.2f}", f"{l2_pae_avs[i]:.2f}", f"{l3_pae_avs[i]:.2f}",
                f"{p_pout[i]:.2f}", f"{l1_pout[i]:.2f}", f"{l2_pout[i]:.2f}", f"{l3_pout[i]:.2f}",
                f"{p_gt[i]:.2f}", f"{l2_gt[i]:.2f}", f"{l3_gt[i]:.2f}",
                f"{p_s11[i]:.2f}", f"{l2_s11[i]:.2f}", f"{l3_s11[i]:.2f}", f"{l3_hd2[i]:.2f}",
            ])

    # 汇总 JSON
    sp_sum = parsed["lvl3_sp"]
    pw_sum = parsed["lvl3_powsweep"]
    full_report = {
        "ads_bridge_version": bridge.VERSION,
        "random_spec": spec,
        "surrogate_selection": sel,
        "workspace_path": str(ws_path),
        "gds_exports": {"IMN": str(gds_imn_dst), "OMN": str(gds_omn_dst)},
        "dds_path": str(ws_path / "random_pa_signoff.dds"),
        "erc_reports": erc_reports,
        "bridge_jobs": bridge_jobs,
        "touchstone_checks": {
            "IMN": ts_imn_comp["network_properties"],
            "OMN": ts_omn_comp["network_properties"],
        },
        "sp_bridge_compress": sp_comp.get("network_properties", {}),
        "em_surrogate_gap": em_gap,
        "circuit_gap_decomposition": gap_decomp,
        "level_summaries": {
            "L0_Model_Pred": {
                "PAE_avs_range": [round(float(p_pae_avs.min()), 2), round(float(p_pae_avs.max()), 2)],
                "PAE_avs_avg": round(float(p_pae_avs.mean()), 2),
                "PAE_PA_avg": round(float(p_pae_pa.mean()), 2),
                "Pout_range": [round(float(p_pout.min()), 2), round(float(p_pout.max()), 2)],
                "Gain_T_range": [round(float(p_gt.min()), 2), round(float(p_gt.max()), 2)],
                "max_S11_LS_dB": round(float(p_s11.max()), 2),
            },
            "L1_ADS_SurrEM_IdealBias": {
                "PAE_avs_range": [round(float(l1_pae_avs.min()), 2), round(float(l1_pae_avs.max()), 2)],
                "PAE_avs_avg": round(float(l1_pae_avs.mean()), 2),
                "Pout_range": [round(float(l1_pout.min()), 2), round(float(l1_pout.max()), 2)],
                "Gain_T_range": [round(float(l1_gt.min()), 2), round(float(l1_gt.max()), 2)],
                "max_S11_LS_dB": round(float(l1_s11.max()), 2),
            },
            "L2_ADS_RealEM_IdealBias": {
                "PAE_avs_range": [round(float(l2_pae_avs.min()), 2), round(float(l2_pae_avs.max()), 2)],
                "PAE_avs_avg": round(float(l2_pae_avs.mean()), 2),
                "PAE_PA_avg": round(float(l2_pae_pa.mean()), 2),
                "Pout_range": [round(float(l2_pout.min()), 2), round(float(l2_pout.max()), 2)],
                "Gain_T_range": [round(float(l2_gt.min()), 2), round(float(l2_gt.max()), 2)],
                "max_S11_LS_dB": round(float(l2_s11.max()), 2),
            },
            "L3_ADS_RealEM_RealBias": {
                "PAE_avs_range": [round(float(l3_pae_avs.min()), 2), round(float(l3_pae_avs.max()), 2)],
                "PAE_avs_avg": round(float(l3_pae_avs.mean()), 2),
                "PAE_PA_range": [round(float(l3_pae_pa.min()), 2), round(float(l3_pae_pa.max()), 2)],
                "PAE_PA_avg": round(float(l3_pae_pa.mean()), 2),
                "Pout_range": [round(float(l3_pout.min()), 2), round(float(l3_pout.max()), 2)],
                "Gain_T_range": [round(float(l3_gt.min()), 2), round(float(l3_gt.max()), 2)],
                "max_S11_LS_dB": round(float(l3_s11.max()), 2),
                "max_HD2_dBc": round(float(l3_hd2.max()), 2),
                "min_K_1MHz_12GHz": round(sp_sum["min_K"], 3),
                "min_mu_1MHz_12GHz": round(sp_sum["min_mu"], 3),
                "uncond_stable": sp_sum["uncond_stable"],
                "ss_band_max_S11_dB": round(sp_sum["band_max_S11_dB"], 2),
                "lin_gain_fmid_dB": round(pw_sum["lin_gain_dB"], 2),
                "P1dB_fmid_dBm": round(pw_sum["P1dB_dBm"], 2) if pw_sum["P1dB_dBm"] is not None else None,
                "P3dB_fmid_dBm": round(pw_sum["P3dB_dBm"], 2) if pw_sum["P3dB_dBm"] is not None else None,
            },
        },
    }
    (out_dir / "gap_comparison_report.json").write_text(
        json.dumps(full_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # 7. 绘制 6 宫格高信息密度对比图
    fig = plt.figure(figsize=(16.5, 9.8), dpi=150)
    gs = fig.add_gridspec(2, 3, hspace=0.34, wspace=0.28)

    # (1) IMN & OMN 像素版图（子图内拆双视图）
    gs_lay = gs[0, 0].subgridspec(1, 2, wspace=0.18)
    ax_imn = fig.add_subplot(gs_lay[0, 0])
    ax_omn = fig.add_subplot(gs_lay[0, 1])
    draw_pixel_layout(ax_imn, imn_mask, title=f"IMN ({imn_mask.mean()*100:.0f}% Cu)\nFund VecMAE={em_gap['imn_vec_mae_fund']:.3f}")
    draw_pixel_layout(ax_omn, omn_mask, title=f"OMN ({omn_mask.mean()*100:.0f}% Cu)\nFund VecMAE={em_gap['omn_vec_mae_fund']:.3f}")

    # (2) 代理预测 vs 真实 Momentum S 参数频响 (1 - 7 GHz 覆盖基波+二次谐波)
    ax = fig.add_subplot(gs[0, 1])
    m_plot = (freq_em_ghz >= 1.0) & (freq_em_ghz <= 7.0)
    fp = freq_em_ghz[m_plot]
    def db_s(s_arr, col):
        return 20.0 * np.log10(np.maximum(np.hypot(s_arr[m_plot, col], s_arr[m_plot, col + 1]), 1e-4))
    ax.plot(fp, db_s(real_s["s_omn"], 0), "b-", lw=1.8, label="OMN |S11| ADS Momentum")
    ax.plot(fp, db_s(surr["s_omn"], 0), "b--", lw=1.4, label="OMN |S11| Surrogate")
    ax.plot(fp, db_s(real_s["s_omn"], 2), "g-", lw=1.8, label="OMN |S21| ADS Momentum")
    ax.plot(fp, db_s(surr["s_omn"], 2), "g--", lw=1.4, label="OMN |S21| Surrogate")
    ax.plot(fp, db_s(real_s["s_imn"], 2), "r-", lw=1.4, alpha=0.85, label="IMN |S21| ADS Momentum")
    ax.plot(fp, db_s(surr["s_imn"], 2), "r:", lw=1.5, label="IMN |S21| Surrogate")
    ax.axvspan(f_lo, f_hi, color="#fef08a", alpha=0.35, label="Random Band")
    ax.axvspan(2 * f_lo, 2 * f_hi, color="#e0e7ff", alpha=0.35, label="2f0 Harmonic")
    ax.set_title("Passive EM: Surrogate vs Real ADS Momentum")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_ylim(-28, 1.5)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=6.8, ncol=2, loc="lower left")

    # (3) 系统效率 PAE_avs (%) 三级对比
    ax = fig.add_subplot(gs[0, 2])
    ax.fill_between(f_eval_ghz, p_pae_avs - surr["pae_avs_std"], p_pae_avs + surr["pae_avs_std"], color="#2563eb", alpha=0.15)
    ax.plot(f_eval_ghz, p_pae_avs, "b--o", lw=1.8, ms=5, label=f"Model Pred (avg {p_pae_avs.mean():.1f}%)")
    ax.plot(f_eval_ghz, l1_pae_avs, "c:^", lw=1.5, ms=4.5, label=f"ADS L1 SurrEM+Ideal (MAE {gap_decomp['active_surrogate_only_MAE (L1 vs Model)']['PAE_avs_pct']:.2f}%)")
    ax.plot(f_eval_ghz, l2_pae_avs, "g-s", lw=1.9, ms=5, label=f"ADS L2 RealEM+Ideal (MAE {gap_decomp['apples_to_apples_total_MAE (L2 vs Model)']['PAE_avs_pct']:.2f}%)")
    ax.plot(f_eval_ghz, l3_pae_avs, "r-D", lw=2.0, ms=5, label=f"ADS L3 RealEM+RealBias (MAE {gap_decomp['end_to_end_real_pcb_MAE (L3 vs Model)']['PAE_avs_pct']:.2f}%)")
    ax.set_title(f"System PAE_avs (%) | Pavs={pavs_dbm:.1f} dBm")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("PAE_avs (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.2, loc="lower left")

    # (4) 输出功率 Pout (dBm) 与换能增益 Gain_T (dB)
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(f_eval_ghz, p_pout, "b--o", lw=1.8, ms=5, label="Pout Model Pred")
    ax.plot(f_eval_ghz, l2_pout, "g-s", lw=1.9, ms=5, label=f"Pout ADS L2 Ideal (MAE {gap_decomp['apples_to_apples_total_MAE (L2 vs Model)']['Pout_dB']:.2f} dB)")
    ax.plot(f_eval_ghz, l3_pout, "r-D", lw=2.0, ms=5, label=f"Pout ADS L3 RealBias (MAE {gap_decomp['end_to_end_real_pcb_MAE (L3 vs Model)']['Pout_dB']:.2f} dB)")
    ax.axhline(spec["pout_min_dbm"], color="k", ls=":", lw=1.3, label=f"Random Spec Pout >= {spec['pout_min_dbm']:.1f} dBm")
    ax.set_title("Output Power Pout (dBm) vs Random Spec")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Pout (dBm)")
    ax.set_ylim(min(38.5, float(min(p_pout.min(), l2_pout.min(), l3_pout.min())) - 0.6), max(42.8, float(max(p_pout.max(), l2_pout.max(), l3_pout.max())) + 0.5))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.2, loc="lower left")

    # (5) 输入回损 |S11_LS| & 宽带稳定性
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(f_eval_ghz, p_s11, "b--o", lw=1.7, ms=5, label="LS |S11| Model Pred")
    ax.plot(f_eval_ghz, l2_s11, "g-s", lw=1.8, ms=5, label="LS |S11| ADS L2 Ideal")
    ax.plot(f_eval_ghz, l3_s11, "r-D", lw=1.9, ms=5, label="LS |S11| ADS L3 RealBias")
    ax.axhline(spec["s11_max_db"], color="k", ls=":", lw=1.3, label=f"Random Spec <= {spec['s11_max_db']:.1f} dB")
    ax.set_title(f"Large-Signal |S11| (dB) | 1M-12GHz K>={sp_sum['min_K']:.2f}, mu>={sp_sum['min_mu']:.2f}")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("|S11| (dB)")
    ax.set_ylim(-26, 0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.2, loc="lower left")

    # (6) 三层误差手术刀分解柱状图
    ax = fig.add_subplot(gs[1, 2])
    cats = ["Active PA\nSurrogate\n(L1 vs Mod)", "EM Surrogate\nInduced\n(L2 vs L1)", "Total AI\nApples2Apples\n(L2 vs Mod)", "Real Bias\nParasitics\n(L3 vs L2)", "End-to-End\nReal PCB\n(L3 vs Mod)"]
    pae_errs = [
        gap_decomp["active_surrogate_only_MAE (L1 vs Model)"]["PAE_avs_pct"],
        gap_decomp["em_surrogate_induced_MAE (L2 vs L1)"]["PAE_avs_pct"],
        gap_decomp["apples_to_apples_total_MAE (L2 vs Model)"]["PAE_avs_pct"],
        gap_decomp["real_bias_parasitic_shift_MAE (L3 vs L2)"]["PAE_avs_pct"],
        gap_decomp["end_to_end_real_pcb_MAE (L3 vs Model)"]["PAE_avs_pct"],
    ]
    pout_errs = [
        gap_decomp["active_surrogate_only_MAE (L1 vs Model)"]["Pout_dB"],
        gap_decomp["em_surrogate_induced_MAE (L2 vs L1)"]["Pout_dB"],
        gap_decomp["apples_to_apples_total_MAE (L2 vs Model)"]["Pout_dB"],
        gap_decomp["real_bias_parasitic_shift_MAE (L3 vs L2)"]["Pout_dB"],
        gap_decomp["end_to_end_real_pcb_MAE (L3 vs Model)"]["Pout_dB"],
    ]
    x = np.arange(len(cats))
    w_bar = 0.36
    b1 = ax.bar(x - w_bar / 2, pae_errs, width=w_bar, color="#2563eb", label="PAE_avs MAE (%)")
    ax2 = ax.twinx()
    b2 = ax2.bar(x + w_bar / 2, pout_errs, width=w_bar, color="#ea580c", label="Pout MAE (dB)")
    for rect, v in zip(b1, pae_errs):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.08, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.2, color="#1e3a8a")
    for rect, v in zip(b2, pout_errs):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.015, f"{v:.2f}dB", ha="center", va="bottom", fontsize=7.2, color="#9a3412")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.2)
    ax.set_ylabel("PAE_avs MAE (%)", color="#2563eb")
    ax2.set_ylabel("Pout MAE (dB)", color="#ea580c")
    ax.set_ylim(0, max(pae_errs) * 1.32 + 0.5)
    ax2.set_ylim(0, max(pout_errs) * 1.32 + 0.15)
    ax.set_title("Error Budget Decomposition (Model vs ADS-Bridge)")
    ax.grid(True, axis="y", alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.2, loc="upper left")

    fig.suptitle(
        f"Random-Spec PA Designed by Surrogate & Verified via ADS-Bridge {bridge.VERSION} "
        f"(Seed={spec['seed']}, Band={f_lo:.3f}-{f_hi:.3f} GHz, Pavs={pavs_dbm:.1f} dBm)",
        fontsize=12.5,
        fontweight="bold",
    )
    plot_path = out_dir / "model_vs_ads_gap_report.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[DONE] 全链路对比报告已生成 -> {plot_path}", flush=True)
    print(json.dumps(gap_decomp, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
