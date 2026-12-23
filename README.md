# PixelPA

**Surrogate-Assisted Inverse Design for RF Power Amplifiers & Pixelated Matching Networks**

[![Latest Release](https://img.shields.io/github/v/release/Raven49963/pixelpa?label=Release&color=blue)](https://github.com/Raven49963/pixelpa/releases/tag/v14.4.0)
[![Hugging Face Weights](https://img.shields.io/badge/Hugging%20Face-Weights%20%26%20Model%20Card-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Ravenqh/pixelpa)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.6-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![License](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

**English** · [简体中文](README_zh.md) · [V14.4 Guide](docs/V14.md) · [User Guide](docs/USER_GUIDE.md) · [Model Card](MODEL_CARD.md) · [Figure Gallery](docs/GALLERY.md)

---

**PixelPA** is an open-source **PyTorch** toolkit for surrogate-assisted electromagnetic (EM) modeling, inverse design, microstrip tuning, and active learning of **GaN RF power amplifiers (PAs)** using **8×8 pixelated copper matching networks**.

Instead of calling full-wave EM and nonlinear circuit solvers for every candidate layout, PixelPA combines:

1. **Physics-informed passive EM surrogates** (learned 64-node **LC lattice** ensembles in V14.4, or rational/topological CNN ensembles in V12/C2–C4/UWB) that map binary `8×8` copper masks to reciprocal, passive two-port **S-parameters** across `0.5–12 GHz` and export standard `50 Ω` **Touchstone (`.s2p`)** files.
2. **Differentiable analytical circuit cascades** for optional split microstrip lines, open-circuit stubs (`16` continuous parameters), and real gate/drain bias networks.
3. **Large-signal active GaN PA ensembles** (`CG2H40010F`) conditioned on multi-harmonic source/load terminations to predict **PAE_avs**, **delivered output power (Pout)**, and **large-signal input reflection (S11)** on CPU or CUDA.
4. **Uncertainty quantification, out-of-domain (OOD) gating, and active learning** (Walsh local sensitivity + constrained noisy EHVI / D-optimal batch acquisition) to prioritize candidates before **Keysight ADS Momentum** and **Harmonic Balance (HB)** verification.

> **Engineering scope:** All released checkpoints and benchmarks are grounded in simulation on a fixed hardware stack-up (`CG2H40010F` GaN HEMT on 20 mil `RO4350B`, 50 Ω). In V14.4, the operational decision is always `SEND_HB` — every shortlisted candidate must still be verified in Keysight ADS Momentum/HB and checked for stability, thermal behavior, full-board coupling, and fabrication tolerances before hardware tape-out.

---

## Table of Contents

- [Visual Overview](#visual-overview)
- [Architecture Pipeline (V14.4)](#architecture-pipeline-v144)
- [Which Workflow & Model Should I Use?](#which-workflow--model-should-i-use)
- [Installation](#installation)
- [Quick Start](#quick-start)
  - [1. V14.4 Scoring, EM Prediction & Microstrip Tuning (Recommended)](#1-v144-scoring-em-prediction--microstrip-tuning-recommended)
  - [2. Predict 2-Port S-Parameters & Export Touchstone (.s2p)](#2-predict-2-port-s-parameters--export-touchstone-s2p)
  - [3. Narrowband Inverse Design with Genetic Algorithm (2.2–2.7 GHz)](#3-narrowband-inverse-design-with-genetic-algorithm-2227-ghz)
  - [4. Wideband Hybrid PA Search (0.5–4.0 GHz)](#4-wideband-hybrid-pa-search-0540-ghz)
  - [5. Python API: Scoring, Walsh Sensitivity & Active Learning](#5-python-api-scoring-walsh-sensitivity--active-learning)
- [Input Mask & Microstrip Conventions](#input-mask--microstrip-conventions)
- [Reference Hardware & Operating Domain](#reference-hardware--operating-domain)
- [Benchmarks & Verification Results](#benchmarks--verification-results)
- [Repository Structure & Documentation Hub](#repository-structure--documentation-hub)
- [Citation](#citation)
- [License & Third-Party Notice](#license--third-party-notice)

---

## Visual Overview

![From 8x8 copper masks to predicted and ADS-simulated S-parameters, PAE, Pout, and large-signal S11](benchmarks/figures/v5-layout-and-pa.png)

*Left to right: binary `8×8` pixelated copper input/output matching networks (IMN/OMN), surrogate-predicted vs. Keysight ADS Momentum two-port S-parameters, and full nonlinear PA metrics (`PAE_avs`, `Pout`, and large-signal `|S11|`) against ADS Harmonic Balance. See all five full-resolution experiment plots in the [Figure Gallery](docs/GALLERY.md).*

---

## Architecture Pipeline (V14.4)

```mermaid
flowchart LR
    A["8x8 Copper Masks (IMN & OMN)"] --> B["Geometry & DRC Validator"]
    B --> C["3x Learned 64-Node LC Lattice EM Ensemble (0.5-12 GHz)"]
    T["Optional 16 Microstrip & Stub Params (mm)"] --> D["Analytical Microstrip & RealBias Cascade"]
    C --> D
    D --> E["5x Active GaN PA Ensemble (32 Physics Features, Harmonics 1-3)"]
    E --> F["Pure / Bounded Hybrid Residual Calibration"]
    F --> G["Joint Uncertainty, OOD Gating & EHVI/D-Opt Acquisition"]
    G --> H["Keysight ADS Momentum & Harmonic Balance Verification"]
```

---

## Which Workflow & Model Should I Use?

PixelPA preserves frozen checkpoints across research milestones so experiments remain reproducible. Choose the workflow that matches your task:

| Workflow / Release | Best For | Band & Drive | Weight Download Command | Primary Entrypoint | Detailed Docs |
| --- | --- | --- | --- | --- | --- |
| **V14.4.0** *(Recommended)* | Scoring pure 8×8 mask pairs, hybrid 16-param microstrip tuning (`--tune`), uncertainty intervals, Walsh flips & EHVI/D-optimal active learning | 2.20–2.70 GHz, 29 dBm *(EM: 0.5–12 GHz)* | `python download_weights.py --v14` | `predict_v14.py`, `v14/` | [docs/V14.md](docs/V14.md) |
| **C2 / C3 / C4** *(Narrowband GA + Adaptation)* | Genetic-algorithm inverse design of IMN/OMN masks, `.s2p` export, and local fine-tuning (`adapt_c4.py`) on new ADS EM sweeps | 2.20–2.70 GHz, 29 dBm *(EM: 0.5–12 GHz)* | `python download_weights.py --research c4 active` | `design_narrowband.py`, `predict_em.py`, `adapt_c4.py` | [docs/INVERSE_DESIGN.md](docs/INVERSE_DESIGN.md), [docs/ACTIVE_LEARNING.md](docs/ACTIVE_LEARNING.md) |
| **UWB 0.5–4.0 GHz** *(v0.1.0)* | Broadband hybrid lumped + pixelated PA optimization & general Touchstone `.s2p` EM screening | 0.5–4.0 GHz, 31.25 dBm *(EM: 0.5–12 GHz)* | `python download_weights.py --all` | `predict_em.py`, `uwb_0p5_4g/design_uwb_0p5_4g_pa.py` | [MODEL_CARD.md](MODEL_CARD.md), [docs/ADS.md](docs/ADS.md) |
| **V12.0.0** *(Frozen Baseline)* | Reproducing the frozen C5 + L_OMN baseline and the documented Pair 12 ADS failure case | 2.20–2.70 GHz, 29 dBm | `python download_weights.py --v12` | `predict_v12.py` | [docs/V12.md](docs/V12.md) |

---

## Installation

PixelPA requires **Python 3.11 or 3.12** and installs cleanly on CPU (with optional CUDA acceleration via PyTorch). No Keysight ADS license is needed for offline surrogate inference, optimization, or tuning.

```bash
git clone https://github.com/Raven49963/pixelpa.git
cd pixelpa

# Create and activate a virtual environment (Linux / macOS)
python3 -m venv .venv
source .venv/bin/activate

# Or on Windows PowerShell:
# python -m venv .venv
# .\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> **Security & Offline Use:** `download_weights.py` fetches pinned checkpoints from [Hugging Face](https://huggingface.co/Ravenqh/pixelpa) (or the v0.1.0 GitHub release) and verifies exact byte sizes and **SHA-256 checksums**. All checkpoints load with PyTorch's safe `weights_only=True` mode. After downloading once, all inference runs fully offline.

---

## Quick Start

### 1. V14.4 Scoring, EM Prediction & Microstrip Tuning (Recommended)

Download the four checksum-verified V14.4 checkpoints (`lattice.pt`, `mesh1423.pt`, `mesh1424.pt`, `active.pt`) and run the complete V14.4 suite on the bundled examples:

```bash
# 1. Download and SHA-256 verify V14.4 checkpoints (~30.7 MB total)
python download_weights.py --v14

# 2. Score a pure 8x8 pixel IMN/OMN pair (CPU, 6 frequencies 2.20-2.70 GHz)
python pixels_momentum/surrogate/predict_v14.py examples/v14_pure.npz pure_out.json

# 3. Score a hybrid pixel + 16-parameter microstrip/stub pair
python pixels_momentum/surrogate/predict_v14.py examples/v14_hybrid.npz hybrid_out.json

# 4. Predict passive 2-port S-parameters only (80 points, 0.5-12 GHz)
python pixels_momentum/surrogate/predict_v14.py examples/v14_pure.npz em_out.json --em-only

# 5. Gradient-optimize 16 microstrip/stub dimensions around bare masks (160 Adam steps; uses CUDA if available)
python pixels_momentum/surrogate/predict_v14.py examples/v14_pure.npz tuned_out.json --tune 160

# 6. Run the release smoke tests (verifies inference, geometry checks, acquisition, and Walsh expansion)
python pixels_momentum/surrogate/test_v14.py
```

> **Note:** `predict_v14.py` intentionally refuses to overwrite an existing output file—choose a fresh `.json` filename for each run.

### 2. Predict 2-Port S-Parameters & Export Touchstone (`.s2p`)

Convert any binary `(8, 8)` copper mask `.npy` file into a standard 80-frequency (`0.5–12 GHz`), `50 Ω` reciprocal Touchstone `.s2p` file ready for Keysight ADS, scikit-rf, or SPICE-compatible circuit simulators:

```bash
# Default UWB passive ensemble (from v0.1.0 release)
python download_weights.py
python pixels_momentum/surrogate/predict_em.py examples/uwb_imn_mask.npy --out predicted_imn.s2p

# Or use the C4 narrowband compact ensemble (pass --device cuda for GPU)
python download_weights.py --research c4
python pixels_momentum/surrogate/predict_em.py examples/uwb_imn_mask.npy \
  --checkpoint weights/research/c4.pt \
  --out predicted_imn_c4.s2p
```

### 3. Narrowband Inverse Design with Genetic Algorithm (2.2–2.7 GHz)

Automatically search paired `8×8` IMN and OMN copper masks against an electrical specification (`min PAE`, `mean PAE`, `min Pout`, optional `max S11`):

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

Each run writes `imn.npy`, `omn.npy`, and `prediction.json` into the new output directory. See [docs/INVERSE_DESIGN.md](docs/INVERSE_DESIGN.md) for all flags and ADS sign-off steps, and [docs/ACTIVE_LEARNING.md](docs/ACTIVE_LEARNING.md) to adapt `c4.pt` with your own Momentum labels via `adapt_c4.py`.

### 4. Wideband Hybrid PA Search (0.5–4.0 GHz)

Run the surrogate-only `0.5–4.0 GHz` hybrid design search combining pixelated matching sections, lumped elements, and a broadband bias network:

```bash
python download_weights.py --all
python pixels_momentum/surrogate/uwb_0p5_4g/design_uwb_0p5_4g_pa.py --out-dir design_run_local
```

This writes the selected masks, predicted S-parameters, lumped values, and PA response curves to `design_run_local/` (uses CUDA automatically when available). To verify generated designs in Keysight ADS, follow [docs/ADS.md](docs/ADS.md).

### 5. Python API: Scoring, Walsh Sensitivity & Active Learning

You can embed V14.4 directly inside custom optimization or active-learning pipelines:

```python
import sys
from pathlib import Path
import numpy as np

# Add surrogate directory to import path when running from the repository root
sys.path.insert(0, str(Path("pixels_momentum/surrogate").resolve()))

from v14.model import Predictor
from v14.acquire import select
from v14.walsh import coefficients, evaluate

# Load bundled pure example: pixels shape (2*N, 8, 8) alternating [IMN_0, OMN_0, ...]
with np.load("examples/v14_pure.npz", allow_pickle=False) as src:
    pixels = src["pixels"]

predictor = Predictor()

# 1. Passive 2-port S-parameters on 80 frequencies (0.5-12 GHz): shape (2*N, 80, 6)
s6 = predictor.em(pixels)

# 2. Full calibrated PA prediction + uncertainty intervals + OOD flags
pred = predictor.predict(pixels)  # pass tl_mm (N, 16) for hybrid microstrip mode
print("Metrics [avg_PAE%, min_PAE%, min_Pout_dBm, worst_S11_dB]:", pred["metrics"][0])
print("Joint half-widths:", pred["width"][0])
print("OOD flag:", pred["ood"][0], "| Decision:", pred["decision"][0])
```

To prepare your own batch `.npz` for `predict_v14.py`:

```python
import numpy as np

# pixels: uint8 array of shape (2*N, 8, 8), alternating IMN_i and OMN_i
# tl (optional): float32 array of shape (N, 16) in mm
np.savez("my_batch.npz", pixels=pixels_2n_8_8, tl=tl_n_16)
```

For local single/pairwise pixel-flip modeling (`v14.walsh.coefficients`, `evaluate`) and constrained noisy EHVI + D-optimal batch selection (`v14.acquire.select`), see [docs/V14.md](docs/V14.md#input-and-output-contract) and [test_v14.py](pixels_momentum/surrogate/test_v14.py).

---

## Input Mask & Microstrip Conventions

### 8×8 Pixelated Copper Mask

- **Format:** Binary NumPy array of shape `(8, 8)` (single mask) or `(2N, 8, 8)` (alternating `[IMN_0, OMN_0, ...]` in V14 `.npz`), values in `{0, 1}` where `1` = copper and `0` = empty dielectric.
- **Port Orientation:** **Port 1** is on the **left edge** (column `0`) and **Port 2** is on the **right edge** (column `7`), with feed anchors centered on **zero-based rows `3` and `4`**: `(3, 0)`, `(4, 0)`, `(3, 7)`, `(4, 7)`. Preserve this port orientation when adapting or exporting layouts.
- **V14 Geometry & DRC Rules (`standard_8x8_connected`):**
  - Strictly binary values (`0` or `1`); neither blank (`0/64`) nor completely solid (`64/64`).
  - All four feed anchor pixels ON.
  - Single 4-connected copper component (no isolated floating islands).
  - Zero diagonal pinches (no corner-only `2×2` checkerboard touches).

### Optional 16-Parameter Microstrip / Stub Vector (`tl` in V14.4 Hybrid Mode)

For each IMN/OMN pair, `tl` has shape `(N, 16)` in **millimeters (mm)** ordered as **IMN before-mask, IMN after-mask, OMN before-mask, OMN after-mask** (4 sections × 4 parameters):

| Parameter per Section | Bounds (mm) | Meaning |
| --- | --- | --- |
| `w_line` | `0.45 – 3.80` | Series microstrip transmission-line width |
| `l_line` | `0.20 – 14.00` | Series microstrip transmission-line length |
| `w_stub` | `0.45 – 3.80` | Shunt open-circuit microstrip stub width |
| `l_stub` | `0.20 – 14.00` | Shunt open-circuit microstrip stub length |

---

## Reference Hardware & Operating Domain

| Specification | Reference Configuration |
| --- | --- |
| **Active Transistor** | Wolfspeed / Cree `CG2H40010F` GaN HEMT (28 V drain, −2.637330 V gate in narrowband verification netlist) |
| **Substrate Stack-up** | Rogers `RO4350B`, nominal 20 mil (`0.508 mm`), $\varepsilon_r = 3.66$, $\tan\delta = 0.0037$ |
| **Pixel Geometry** | `1.80 mm` copper pixels on `1.72 mm` pitch (`13.84 mm` patch span excluding feeds), `50 Ω` reference |
| **Passive EM Output** | 80 uniform points across `0.5–12.0 GHz` (`Re/Im` of `S11, S21, S22`; reciprocal `S12 = S21`) |
| **Narrowband PA Spec (V14 / V12 / C2–C4)** | `29 dBm` available source power, `2.20–2.70 GHz` (6-pt 100 MHz surrogate / 11-pt 50 MHz ADS): Mean `PAE_avs ≥ 58%`, Min `PAE_avs ≥ 50%`, Min `Pout ≥ 38.5 dBm`, Worst `S11 ≤ −7 dB` |
| **Wideband PA Spec (UWB v0.1.0)** | `31.25 dBm` drive, `0.5–4.0 GHz` hybrid pixelated + lumped matching |

---

## Benchmarks & Verification Results

![PixelPA C4 blind evaluation showing EM errors, PA efficiency, and ADS review decisions](benchmarks/figures/c4-ads-verification.png)

*C4 blind ADS verification across 30 candidate PAs at `29 dBm` (`2.2–2.7 GHz`): ADS Harmonic Balance confirmed 18/30 passed targets; the frozen C4 rule auto-accepted 6 (0 false releases), routed 19 to HB, and rejected 5 (0 missed passes).*

### Summary Across Released Benchmarks

| Release / Benchmark | Scope | Key Simulated Result vs. Keysight ADS | Artifact |
| --- | --- | --- | --- |
| **V14.4 Hybrid Holdouts** | 56 historical cores (2.20–2.70 GHz, 29 dBm) | Worst-band S11 MAE `0.371 → 0.166 dB` (vs. V14.3); bias `+0.371 → −0.006 dB`; joint coverage `52/56 → 56/56`; 4-spec passes `32/56` | [v14_validation.json](benchmarks/v14_validation.json) |
| **V14.4 New Targeted Cores** | 8 new hybrid cores + 8 pure cores | Hybrid: S11 MAE `0.432 → 0.201 dB`, `8/8` passed 6-pt & 11-pt HB. Pure: `8/8` passed 6-pt HB; `7/8` passed first 11-pt sweep (1 unresolved at 2.20 GHz passed two rechecks) | [v14_validation.json](benchmarks/v14_validation.json) |
| **V14.4 Reproducible Examples** | Bundled `v14_pure.npz` & `v14_hybrid.npz` | Pure (11-pt ADS): `65.98%` avg PAE, `56.88%` min PAE, `39.75 dBm` min Pout, `−8.82 dB` worst S11. Hybrid (11-pt ADS): `65.51%` avg PAE, `61.07%` min PAE, `40.10 dBm` min Pout, `−10.23 dB` worst S11 | [v14_pure_ads11.json](benchmarks/v14_pure_ads11.json), [v14_hybrid_ads11.json](benchmarks/v14_hybrid_ads11.json) |
| **C4 Blind Audit (Step 8)** | 30 narrowband PA designs, 29 dBm | `30/30` converged, `18/30` passed; raw PAE MAE `1.458 pp` (vs. `1.539` C2 / `1.614` C3); gated triage: `0/6` false releases, `0/18` missed good, `19/30` to HB | [step8_final_ads_verify_summary.json](benchmarks/step8_final_ads_verify_summary.json) |
| **V12 Frozen Baseline** | 30 STEP12 designs, 29 dBm | 6-freq PAE MAE `1.48 pp`, S11 MAE `0.706 dB`; includes reproducible Pair 12 failure case (pred `53.75%` / `−9.07 dB` vs. ADS `44.71%` / `−4.87 dB`) | [v12_validation.json](benchmarks/v12_validation.json) |
| **UWB 0.5–4.0 GHz Hybrid PA** | 15-pt & 141-pt ADS sweep at 31.25 dBm | 15-pt surrogate MAE: `1.674 pp` PAE_avs, `0.195 dB` Pout, `0.896 dB` S11; 141-pt ADS: min/mean PAE `27.81%/44.35%`, min Pout `39.24 dBm`, worst S11 `−10.15 dB` *(24 pts via power continuation)* | [uwb_0p5_4g_signoff_report.json](benchmarks/uwb_0p5_4g_signoff_report.json) |

*All figures above are simulation benchmarks. Analytical transmission-line cascades omit full-board coupling, and aggregate MAE does not guarantee band-edge or high-Q resonance accuracy. Always perform independent ADS Momentum/HB, stability, thermal, and hardware verification.*

---

## Repository Structure & Documentation Hub

```text
pixelpa/
├── download_weights.py              # SHA-256 verified checkpoint downloader (--v14, --v12, --research, --all)
├── requirements.txt                 # Minimal CPU/CUDA runtime dependencies (numpy, matplotlib, torch)
├── examples/                        # Ready-to-run .npz / .npy masks (v14_pure, v14_hybrid, v12_pair12, uwb)
├── pixels_momentum/
│   ├── generate_pixels.py           # Pixelated layout generation helpers
│   ├── batch_momentum.py            # Batch Momentum automation driver
│   └── surrogate/
│       ├── predict_v14.py           # V14.4 CLI: pure/hybrid scoring, --em-only, --tune
│       ├── test_v14.py              # V14.4 release smoke tests
│       ├── v14/                     # Learned LC lattice, hybrid TL tuner, OOD/risk gating, Walsh & EHVI/D-opt
│       ├── predict_v12.py           # V12 frozen baseline CLI
│       ├── predict_em.py            # Passive 2-port S-parameter -> Touchstone (.s2p) exporter
│       ├── design_narrowband.py     # Genetic-algorithm narrowband PA inverse design CLI
│       ├── adapt_c4.py              # Local fine-tuning of C4 ensemble on new Momentum .npz labels
│       └── uwb_0p5_4g/              # 0.5-4.0 GHz hybrid PA design & ADS verification pipeline
├── benchmarks/                      # JSON audit logs, ADS curves, and high-res figures
└── docs/                            # Technical manuals and SHA-256 weight registries
```

### Documentation Index

- **[V14.4 Architecture, Commands & Benchmarks](docs/V14.md)** — Learned LC lattice, hybrid microstrip tuning, Walsh expansion, and EHVI/D-optimal acquisition.
- **[User Guide & Model Parameter Reference](docs/USER_GUIDE.md)** — Checkpoint comparison, I/O schemas, electrical conventions, and troubleshooting.
- **[Narrowband Inverse Design Guide](docs/INVERSE_DESIGN.md)** — Writing a design brief, running the GA search, and closing the loop in ADS.
- **[Active Learning & C4 Adaptation Guide](docs/ACTIVE_LEARNING.md)** — Preparing Momentum `.npz` archives, reflection-safe splits, and fine-tuning `c4.pt`.
- **[Keysight ADS Verification Workflow](docs/ADS.md)** — Setting `RF_ADS_*` environment variables for Momentum and HB sign-off.
- **[V12 Stable Inference Guide](docs/V12.md)** — Frozen C5 baseline and reproducible Pair 12 failure case.
- **[Figure Gallery](docs/GALLERY.md)** — Full-resolution plots comparing surrogate predictions and ADS simulations.
- **[Model Card](MODEL_CARD.md)** — Complete model families, training methodology, and scope limitations.

---

## Citation

If you use PixelPA, its checkpoints, or its benchmark artifacts in your research or engineering workflow, please cite this repository:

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

## License & Third-Party Notice

Project source code, benchmark artifacts, and released PyTorch checkpoints are licensed under the **[Apache-2.0 License](LICENSE)**. Keysight ADS, Momentum, third-party PDKs, proprietary transistor models (`CG2H40010F`), and foundry workspaces are separate third-party dependencies not distributed in this repository. See [NOTICE](NOTICE) for details.
