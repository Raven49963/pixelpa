# PixelPA

**面向射频功率放大器与像素化匹配网络的代理辅助逆向设计框架**

[![Latest Release](https://img.shields.io/github/v/release/Raven49963/pixelpa?label=Release&color=blue)](https://github.com/Raven49963/pixelpa/releases/tag/v14.4.0)
[![Hugging Face Weights](https://img.shields.io/badge/Hugging%20Face-Weights%20%26%20Model%20Card-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Ravenqh/pixelpa)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.6-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![License](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

[English](README.md) · **简体中文** · [V14.4 技术文档](docs/V14.md) · [使用指南与参数参考](docs/USER_GUIDE.md) · [模型卡](MODEL_CARD.md) · [图表画廊](docs/GALLERY.md)

---

**PixelPA** 是一个基于 **PyTorch** 的开源射频与微波电路 AI 辅助设计工具包，专注于 **GaN 射频功率放大器（RF Power Amplifier）** 与 **8×8 像素化铜箔匹配网络（Pixelated Matching Network）** 的电磁（EM）代理建模、逆向设计、微带线连续调优及主动学习闭环。

相比对每个候选版图直接调用耗时昂贵的全波电磁仿真与非线性电路仿真，PixelPA 将以下四个模块组合成端到端可微/快速筛选流水线：

1. **物理引导的无源电磁代理模型**：V14.4 采用 3 个可学习的 **64 节点 LC 晶格（LC Lattice）** 集成模型（V12 / C2–C4 / UWB 采用有理函数与拓扑特征卷积网络），将二值 `8×8` 铜箔掩膜直接映射到 `0.5–12 GHz` 互易无源二端口 **S 参数**，并支持一键导出标准 `50 Ω` **Touchstone (`.s2p`)** 文件。
2. **可微解析微带级联与真实偏置网络**：支持在像素匹配网络两侧级联可选的微带线与开路枝节（共 `16` 个连续几何尺寸参数）以及真实栅极/漏极偏置网络（RealBias）。
3. **大信号有源 GaN 功放代理集成**：基于 `CG2H40010F` 器件的 5 成员残差 MLP 集成（融合基波与 2/3 次谐波源/负载反射系数等 32 维物理特征），在 CPU 或 CUDA 上快速预测 **PAE_avs（功率附加效率）**、**输出功率 Pout** 及 **大信号输入回波损耗 S11**。
4. **不确定性量化、分布外（OOD）门控与主动学习**：内置联合预测区间、D2 汉明距离 OOD 风险标记、局部像素翻转 Walsh 展开，以及带约束噪声超体积增益（Constrained Noisy EHVI）+ D-最优批量采集函数，用于在 **Keysight ADS Momentum** 与 **谐波平衡（Harmonic Balance, HB）** 验证前高效排序候选方案。

> **工程适用范围声明**：仓库内所有公开权重与基准数据均基于特定硬件工艺栈（`CG2H40010F` GaN HEMT + `20 mil RO4350B` 基板，50 Ω）的仿真验证。在 V14.4 中，公开推理接口的操作决策始终输出 `SEND_HB`——所有入围候选版图在流片/制板前，仍需使用 Keysight ADS 进行独立的 Momentum 电磁仿真、HB 大信号验证、全频段稳定性、热分析、整板耦合及加工公差检查。

---

## 目录

- [效果预览](#效果预览)
- [V14.4 系统架构](#v144-系统架构)
- [版本与工作流选型指南](#版本与工作流选型指南)
- [环境安装](#环境安装)
- [快速上手](#快速上手)
  - [1. V14.4 评分、纯 EM 预测与微带线梯度调优（推荐）](#1-v144-评分纯-em-预测与微带线梯度调优推荐)
  - [2. 预测二端口 S 参数并导出 Touchstone (.s2p)](#2-预测二端口-s-参数并导出-touchstone-s2p)
  - [3. 窄带像素匹配网络遗传算法逆向设计（2.2–2.7 GHz）](#3-窄带像素匹配网络遗传算法逆向设计2227-ghz)
  - [4. 超宽带混合功放逆向搜索（0.5–4.0 GHz）](#4-超宽带混合功放逆向搜索0540-ghz)
  - [5. Python API 调用（批量打分、Walsh 敏感度与主动学习）](#5-python-api-调用批量打分walsh-敏感度与主动学习)
- [输入掩膜与微带参数规范](#输入掩膜与微带参数规范)
- [参考硬件平台与设计域](#参考硬件平台与设计域)
- [基准测试与 ADS 验证汇总](#基准测试与-ads-验证汇总)
- [仓库结构与文档导航](#仓库结构与文档导航)
- [引用方式](#引用方式)
- [开源协议与第三方声明](#开源协议与第三方声明)

---

## 效果预览

![从 8x8 像素铜箔掩膜到代理模型与 ADS 仿真 S 参数、效率、输出功率与大信号 S11 的对比](benchmarks/figures/v5-layout-and-pa.png)

*从左至右：`8×8` 输入/输出像素化铜箔匹配网络（IMN/OMN）、代理模型与 Keysight ADS Momentum 的 S 参数对比，以及全电路非线性指标（`PAE_avs`、`Pout`、大信号 `|S11|`）与 ADS 谐波平衡仿真的对比。查看全部 5 张高分辨率实验图请访问 [图表画廊](docs/GALLERY.md)。*

---

## V14.4 系统架构

```mermaid
flowchart LR
    A["8x8 像素铜箔掩膜 (IMN 与 OMN)"] --> B["几何连通性与 DRC 校验"]
    B --> C["3 成员 64 节点可学习 LC 晶格 EM 代理 (0.5-12 GHz)"]
    T["可选 16 维微带线与开路枝节参数 (mm)"] --> D["解析微带线与 RealBias 偏置级联"]
    C --> D
    D --> E["5 成员有源 GaN PA 集成 (32 维谐波物理特征)"]
    E --> F["纯像素 / 有界混合残差校准"]
    F --> G["联合不确定性区间、OOD 门控与 EHVI/D-Opt 采样"]
    G --> H["Keysight ADS Momentum 与谐波平衡验证"]
```

---

## 版本与工作流选型指南

PixelPA 完整保留了各阶段冻结模型以便学术复现与消融对比。请按实际任务选择入口：

| 版本 / 系列 | 适用场景 | 频段与激励 | 权重下载命令 | 核心脚本 | 详细文档 |
| --- | --- | --- | --- | --- | --- |
| **V14.4.0** *(推荐)* | 纯像素 IMN/OMN 打分、16 维微带线混合匹配与梯度优化 (`--tune`)、不确定性区间评估、Walsh 翻转分析、EHVI/D-最优主动学习 | 2.20–2.70 GHz, 29 dBm *(无源 EM: 0.5–12 GHz)* | `python download_weights.py --v14` | `predict_v14.py`, `v14/` | [docs/V14.md](docs/V14.md) |
| **C2 / C3 / C4** *(窄带 GA 搜索与微调)* | 基于遗传算法自动逆向搜索 IMN/OMN 掩膜、导出 `.s2p`、使用自有 ADS Momentum 数据本地微调 `c4.pt` | 2.20–2.70 GHz, 29 dBm *(无源 EM: 0.5–12 GHz)* | `python download_weights.py --research c4 active` | `design_narrowband.py`, `predict_em.py`, `adapt_c4.py` | [docs/INVERSE_DESIGN.md](docs/INVERSE_DESIGN.md), [docs/ACTIVE_LEARNING.md](docs/ACTIVE_LEARNING.md) |
| **UWB 0.5–4.0 GHz** *(v0.1.0)* | 超宽带集总元件 + 像素混合功放搜索、通用 Touchstone `.s2p` 无源电磁预测 | 0.5–4.0 GHz, 31.25 dBm *(无源 EM: 0.5–12 GHz)* | `python download_weights.py --all` | `predict_em.py`, `uwb_0p5_4g/design_uwb_0p5_4g_pa.py` | [MODEL_CARD.md](MODEL_CARD.md), [docs/ADS.md](docs/ADS.md) |
| **V12.0.0** *(冻结基线)* | 复现冻结版 C5 + L_OMN 基线模型及文档化的 Pair 12 ADS 失效对照案例 | 2.20–2.70 GHz, 29 dBm | `python download_weights.py --v12` | `predict_v12.py` | [docs/V12.md](docs/V12.md) |

---

## 环境安装

需要 **Python 3.11 或 3.12**。离线代理推理、微带调优与遗传算法搜索仅依赖 NumPy、PyTorch 与 Matplotlib，**无需本地安装 Keysight ADS**（仅最终电磁/谐波平衡签核阶段需要 ADS）。

```bash
git clone https://github.com/Raven49963/pixelpa.git
cd pixelpa

# 创建并激活虚拟环境 (Linux / macOS)
python3 -m venv .venv
source .venv/bin/activate

# Windows PowerShell 环境：
# python -m venv .venv
# .\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> **安全性与离线部署**：`download_weights.py` 从 [Hugging Face](https://huggingface.co/Ravenqh/pixelpa)（或 GitHub v0.1.0 Release）拉取锁定版本的权重，自动校验字节大小与 **SHA-256 摘要**；所有模型均使用 PyTorch 安全模式 `weights_only=True` 加载。首次下载完成后可完全离线运行。

---

## 快速上手

### 1. V14.4 评分、纯 EM 预测与微带线梯度调优（推荐）

下载并校验 V14.4 的四个权重文件（`lattice.pt`、`mesh1423.pt`、`mesh1424.pt`、`active.pt`，共约 30.7 MB），即可在 CPU 上运行全套示例：

```bash
# 1. 下载并 SHA-256 校验 V14.4 权重
python download_weights.py --v14

# 2. 对纯像素 8x8 IMN/OMN 对打分（2.20-2.70 GHz 六频点）
python pixels_momentum/surrogate/predict_v14.py examples/v14_pure.npz pure_out.json

# 3. 对像素 + 16 维微带线/开路枝节混合方案打分
python pixels_momentum/surrogate/predict_v14.py examples/v14_hybrid.npz hybrid_out.json

# 4. 仅预测无源二端口 S 参数（0.5-12 GHz，80 频点）
python pixels_momentum/surrogate/predict_v14.py examples/v14_pure.npz em_out.json --em-only

# 5. 在裸像素掩膜基础上梯度优化 16 维微带线/枝节尺寸（160 步 Adam；有 CUDA 时自动加速）
python pixels_momentum/surrogate/predict_v14.py examples/v14_pure.npz tuned_out.json --tune 160

# 6. 运行官方冒烟测试（验证推理精度、几何校验、主动学习采集与 Walsh 展开）
python pixels_momentum/surrogate/test_v14.py
```

> **提示**：`predict_v14.py` 默认禁止覆盖已有输出文件，每次运行请指定新的 `.json` 路径。

### 2. 预测二端口 S 参数并导出 Touchstone (`.s2p`)

将任意二值 `(8, 8)` 铜箔掩膜 `.npy` 文件转换为 `0.5–12 GHz`（80 频点）、`50 Ω` 互易二端口 Touchstone `.s2p` 文件，可直接导入 Keysight ADS、scikit-rf 等射频仿真工具：

```bash
# 使用默认 UWB 无源集成模型（v0.1.0）
python download_weights.py
python pixels_momentum/surrogate/predict_em.py examples/uwb_imn_mask.npy --out predicted_imn.s2p

# 或使用 C4 紧凑窄带模型（如需 GPU 加速可添加 --device cuda）
python download_weights.py --research c4
python pixels_momentum/surrogate/predict_em.py examples/uwb_imn_mask.npy \
  --checkpoint weights/research/c4.pt \
  --out predicted_imn_c4.s2p
```

### 3. 窄带像素匹配网络遗传算法逆向设计（2.2–2.7 GHz）

指定目标频点、驱动功率、效率、输出功率与可选 S11 约束，自动演化生成成对的 `8×8` IMN 与 OMN 版图：

```bash
python download_weights.py --research c4 active
python pixels_momentum/surrogate/design_narrowband.py \
  --checkpoint weights/research/c4.pt \
  --active weights/full_pa/full_pa_active_surrogate.pt \
  --freq-ghz 2.2 2.3 2.4 2.5 2.6 2.7 \
  --drive-dbm 29 \
  --min-pae 50 --avg-pae 58 --min-pout 38.5 \
  --population 96 --generations 16 --seed 2026 \
  --out design_run_c4_2026
```

运行完成后会在输出目录生成 `imn.npy`、`omn.npy` 与 `prediction.json`。详细参数说明与 ADS 闭环验证步骤见 [docs/INVERSE_DESIGN.md](docs/INVERSE_DESIGN.md)，基于自有仿真标签本地微调 `c4.pt` 见 [docs/ACTIVE_LEARNING.md](docs/ACTIVE_LEARNING.md)。

### 4. 超宽带混合功放逆向搜索（0.5–4.0 GHz）

运行 `0.5–4.0 GHz` 像素 + 集总元件混合功放代理搜索（若检测到 CUDA 会自动启用 GPU）：

```bash
python download_weights.py --all
python pixels_momentum/surrogate/uwb_0p5_4g/design_uwb_0p5_4g_pa.py --out-dir design_run_local
```

输出目录包含优选掩膜、预测 S 参数、集总元件参数与预测功放曲线。在 Keysight ADS 中独立验证请参考 [docs/ADS.md](docs/ADS.md)。

### 5. Python API 调用（批量打分、Walsh 敏感度与主动学习）

在自定义优化或主动学习脚本中可直接调用 V14.4 Python 接口：

```python
import sys
from pathlib import Path
import numpy as np

# 从仓库根目录运行时，将 surrogate 目录加入导入路径
sys.path.insert(0, str(Path("pixels_momentum/surrogate").resolve()))

from v14.model import Predictor
from v14.acquire import select
from v14.walsh import coefficients, evaluate

with np.load("examples/v14_pure.npz", allow_pickle=False) as src:
    pixels = src["pixels"]  # 形状 (2*N, 8, 8)，按 [IMN_0, OMN_0, ...] 交替排列

predictor = Predictor()

# 1. 仅预测 80 频点二端口 S 参数 (0.5-12 GHz)，输出形状 (2*N, 80, 6)
s6 = predictor.em(pixels)

# 2. 完整功放性能预测、联合不确定性半宽及 OOD 风险检测（混合模式传入 tl_mm）
pred = predictor.predict(pixels)
print("指标 [avg_PAE%, min_PAE%, min_Pout_dBm, worst_S11_dB]:", pred["metrics"][0])
print("联合不确定性半宽:", pred["width"][0])
print("OOD 标记:", pred["ood"][0], "| 工程决策:", pred["decision"][0])
```

打包自定义批量 `.npz` 文件供 `predict_v14.py` 使用：

```python
import numpy as np

# pixels: uint8 数组，形状 (2*N, 8, 8)，依次交替存放 IMN_i 和 OMN_i
# tl (可选): float32 数组，形状 (N, 16)，单位 mm
np.savez("my_batch.npz", pixels=pixels_2n_8_8, tl=tl_n_16)
```

局部单/双像素翻转建模（`v14.walsh`）与有限池多目标主动采样（`v14.acquire.select`）的完整契约见 [docs/V14.md](docs/V14.md#input-and-output-contract) 与 [test_v14.py](pixels_momentum/surrogate/test_v14.py)。

---

## 输入掩膜与微带参数规范

### 8×8 像素铜箔掩膜

- **数据格式**：二值 NumPy 数组，单掩膜形状 `(8, 8)`，V14 批量输入形状 `(2N, 8, 8)`（按 `[IMN_0, OMN_0, ...]` 交替排列）。`1` 表示铜箔，`0` 表示无铜介质。
- **端口方向**：**Port 1（左侧）** 位于第 `0` 列，**Port 2（右侧）** 位于第 `7` 列，馈电锚点固定在 **0 起始的第 `3`、`4` 行**，即 `(3, 0)`、`(4, 0)`、`(3, 7)`、`(4, 7)`。迁移或导出版图时务必保持端口朝向一致。
- **V14 几何合法性与制造 DRC 约束（`standard_8x8_connected`）**：
  - 严格为 `{0, 1}` 二值，拒绝全空（`0/64`）与全满实心块（`64/64`）；
  - 4 个端口馈电锚点必须全部为铜箔；
  - 仅允许单个 4-连通铜箔连通域（禁止孤立浮空铜岛）；
  - 零对角线尖角粘连（禁止 `2×2` 棋盘格对角接触，满足 PCB 制造规则）。

### 可选 16 维微带线 / 开路枝节参数（V14.4 混合模式 `tl`）

每组 IMN/OMN 对对应一行 `16` 个浮点数（单位 **mm**），按 **IMN 掩膜前、IMN 掩膜后、OMN 掩膜前、OMN 掩膜后** 顺序排列（4 段 × 4 参数）：

| 每段参数 | 取值范围 (mm) | 物理含义 |
| --- | --- | --- |
| `w_line` | `0.45 – 3.80` | 串联微带传输线宽度 |
| `l_line` | `0.20 – 14.00` | 串联微带传输线长度 |
| `w_stub` | `0.45 – 3.80` | 并联开路微带枝节宽度 |
| `l_stub` | `0.20 – 14.00` | 并联开路微带枝节长度 |

---

## 参考硬件平台与设计域

| 配置项 | 参考设计规格 |
| --- | --- |
| **有源晶体管** | Wolfspeed / Cree `CG2H40010F` GaN HEMT（窄带验证网表中漏压 `28 V`、栅压 `−2.637330 V`） |
| **基板叠层** | Rogers `RO4350B`，标称厚度 `20 mil`（`0.508 mm`），$\varepsilon_r = 3.66$，$\tan\delta = 0.0037$ |
| **像素几何尺寸** | 单个铜箔像素宽 `1.80 mm`，间距 `1.72 mm`（不含馈线区总跨度 `13.84 mm`），参考阻抗 `50 Ω` |
| **无源 EM 输出** | `0.5–12.0 GHz` 共 80 个均匀频点（按顺序输出 `S11, S21, S22` 实部/虚部，互易 `S12 = S21`） |
| **窄带指标（V14 / V12 / C2–C4）** | 可用源功率 `29 dBm`，`2.20–2.70 GHz`（代理 6 频点 100 MHz / ADS 11 频点 50 MHz）：平均 `PAE_avs ≥ 58%`、最小 `PAE_avs ≥ 50%`、最小 `Pout ≥ 38.5 dBm`、最差 `S11 ≤ −7 dB` |
| **超宽带指标（UWB v0.1.0）** | 驱动功率 `31.25 dBm`，`0.5–4.0 GHz` 像素 + 集总混合匹配 |

---

## 基准测试与 ADS 验证汇总

![PixelPA C4 盲测评估：EM 误差、PA 效率与 ADS 审校决策](benchmarks/figures/c4-ads-verification.png)

*C4 在 30 组盲测功放候选（`29 dBm`，`2.2–2.7 GHz`）上的 Keysight ADS 验证：HB 确认 18/30 达标；冻结 C4 规则自动放行 6 个（0 误放）、送审 HB 19 个、安全拒绝 5 个（0 漏判）。*

| 发布 / 基准项 | 评测范围 | 相对 Keysight ADS 的核心仿真结果 | 原始数据 |
| --- | --- | --- | --- |
| **V14.4 历史留出集** | 56 组历史核心混合方案（2.20–2.70 GHz, 29 dBm） | 最差带内 S11 MAE 从 `0.371` 降至 `0.166 dB`（较 V14.3）；偏差 `+0.371 → −0.006 dB`；联合区间覆盖 `52/56 → 56/56`；四项全达标 `32/56` | [v14_validation.json](benchmarks/v14_validation.json) |
| **V14.4 新增目标核心** | 8 组新增混合 + 8 组纯像素核心 | 混合版：S11 MAE `0.432 → 0.201 dB`，6 频点与 11 频点 HB 均 `8/8` 通过。纯像素版：6 频点 `8/8` 通过，首次 11 频点 `7/8` 通过（1 例 2.20 GHz 未收敛经两次复算通过） | [v14_validation.json](benchmarks/v14_validation.json) |
| **V14.4 可复现示例** | 内置 `v14_pure.npz` 与 `v14_hybrid.npz` | 纯像素（11 点 ADS）：平均 PAE `65.98%`、最小 PAE `56.88%`、最小 Pout `39.75 dBm`、最差 S11 `−8.82 dB`。混合版（11 点 ADS）：`65.51%` / `61.07%` / `40.10 dBm` / `−10.23 dB` | [v14_pure_ads11.json](benchmarks/v14_pure_ads11.json), [v14_hybrid_ads11.json](benchmarks/v14_hybrid_ads11.json) |
| **C4 盲测审计（Step 8）** | 30 组窄带候选功放，29 dBm | `30/30` 收敛、`18/30` 达标；原始 PAE 曲线 MAE `1.458 pp`（对比 C2 `1.539` / C3 `1.614`）；三区门控：`0/6` 误放、`0/18` 漏判、`19/30` 送审 HB | [step8_final_ads_verify_summary.json](benchmarks/step8_final_ads_verify_summary.json) |
| **V12 冻结基线** | 30 组 STEP12 设计，29 dBm | 6 频点 PAE MAE `1.48 pp`、S11 MAE `0.706 dB`；内置可复现的 Pair 12 失效案例（预测 `53.75% / −9.07 dB` vs. ADS `44.71% / −4.87 dB`） | [v12_validation.json](benchmarks/v12_validation.json) |
| **UWB 0.5–4.0 GHz 混合功放** | 31.25 dBm 下 15 点及 141 点 ADS 扫频 | 15 点端到端 MAE：PAE_avs `1.674 pp`、Pout `0.195 dB`、S11 `0.896 dB`；141 点 ADS：最小/平均 PAE `27.81%/44.35%`、最小 Pout `39.24 dBm`、最差 S11 `−10.15 dB` *(其中 24 点经功率延拓恢复)* | [uwb_0p5_4g_signoff_report.json](benchmarks/uwb_0p5_4g_signoff_report.json) |

*以上所有指标均为仿真基准。解析微带级联未计入整板互耦效应，平均误差较低不代表所有频带边缘或高 Q 谐振均无误差，工程落地前请务必完成完整 ADS Momentum/HB、稳定性、热与实测验证。*

---

## 仓库结构与文档导航

```text
pixelpa/
├── download_weights.py              # 带 SHA-256 校验的权重下载工具 (--v14, --v12, --research, --all)
├── requirements.txt                 # 精简依赖 (numpy, matplotlib, torch)
├── examples/                        # 开箱即用的示例掩膜 (.npz / .npy)
├── pixels_momentum/
│   ├── generate_pixels.py           # 像素版图生成脚本
│   ├── batch_momentum.py            # Momentum 批处理驱动
│   └── surrogate/
│       ├── predict_v14.py           # V14.4 命令行入口：纯/混合打分、--em-only、--tune
│       ├── test_v14.py              # V14.4 冒烟测试集
│       ├── v14/                     # LC 晶格模型、微带梯度调优器、OOD 风险门控、Walsh 与 EHVI/D-opt
│       ├── predict_v12.py           # V12 冻结基线推理入口
│       ├── predict_em.py            # 无源二端口 S 参数预测与 Touchstone (.s2p) 导出
│       ├── design_narrowband.py     # 窄带功放遗传算法逆向搜索入口
│       ├── adapt_c4.py              # 基于本地 Momentum .npz 数据的 C4 微调脚本
│       └── uwb_0p5_4g/              # 0.5-4.0 GHz 宽带混合功放设计与 ADS 验证链路
├── benchmarks/                      # JSON 审计记录、ADS 曲线数据与高分辨率图表
└── docs/                            # 详细技术文档与 SHA-256 权重清单
```

### 完整文档目录

- **[V14.4 架构、命令与基准 (English)](docs/V14.md)** — LC 晶格、微带混合调优、Walsh 展开与 EHVI/D-最优采样详解。
- **[使用指南与模型参数参考 (English)](docs/USER_GUIDE.md)** — 全系列权重选型、数据格式契约、电气接口定义与常见问题排查。
- **[窄带逆向设计指南 (English)](docs/INVERSE_DESIGN.md)** — 指标定义、遗传算法搜索及 ADS 闭环验证流程。
- **[主动学习与 C4 微调指南 (English)](docs/ACTIVE_LEARNING.md)** — Momentum `.npz` 数据集构建、反射安全划分与本地微调方法。
- **[Keysight ADS 验证集成 (English)](docs/ADS.md)** — `RF_ADS_*` 环境变量配置与 Momentum / HB 自动化验证。
- **[V12 稳定推理指南 (English)](docs/V12.md)** — 冻结 C5 基线及 Pair 12 失效复现指南。
- **[实验图表画廊 (English)](docs/GALLERY.md)** — 5 张高分辨率对比图与详细物理分析。
- **[模型卡 (English)](MODEL_CARD.md)** — 各模型家族、训练细节、性能边界与局限性。

---

## 引用方式

如果在科研论文或工程项目中使用了 PixelPA 的代码、预训练权重或基准数据，欢迎引用：

```bibtex
@software{pixelpa2026,
  author       = {Raven49963},
  title        = {PixelPA: Surrogate-Assisted Inverse Design for RF Power Amplifiers},
  year         = {2026},
  version      = {v14.4.0},
  url          = {https://github.com/Raven49963/pixelpa}
}
```

---

## 开源协议与第三方声明

项目源码、基准审计文件及公开 PyTorch 模型权重基于 **[Apache-2.0 协议](LICENSE)** 开源。Keysight ADS、Momentum、第三方 PDK、专有器件模型（如 `CG2H40010F`）及晶圆厂文件均属于独立第三方依赖，不包含在本仓库中。详见 [NOTICE](NOTICE)。
