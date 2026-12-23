# PixelPA User Guide & Model Parameter Reference

This guide covers environment setup, checkpoint selection across **V14.4**, **V12**, **C2–C4**, and **UWB (0.5–4 GHz)** model families, input/output data schemas, electrical conventions, and troubleshooting.

In PixelPA, a passive surrogate maps one binary `8×8` copper mask to a reciprocal two-port across `0.5–12 GHz`. A complete power amplifier (PA) evaluation combines paired input and output matching masks (IMN and OMN), optional split microstrip/stub sections (in V14.4), a fixed gate/drain bias-network cascade, and an active-core ensemble. Use passive predictions for fast EM screening and system predictions for ranking candidates; perform final electrical sign-off in Keysight ADS Momentum and harmonic balance (HB).

---

## 1. Environment Setup & Offline Installation

Use **Python 3.11 or 3.12** in a clean virtual environment. CPU inference requires only NumPy, PyTorch (`>= 2.6`), and Matplotlib. Internet access is needed only once to install dependencies and download checkpoints; subsequent inference runs offline.

```sh
git clone https://github.com/Raven49963/pixelpa.git
cd pixelpa
python -m pip install -r requirements.txt
```

### Downloading Verified Checkpoints

`download_weights.py` checks exact file sizes and SHA-256 hashes before placing checkpoints into the checkout. All models load with PyTorch's `weights_only=True` mode.

| Command | Checkpoints Downloaded | Registry |
| --- | --- | --- |
| `python download_weights.py --v14` | V14.4 LC lattice ensemble (`lattice.pt`, `mesh1423.pt`, `mesh1424.pt`) + 5-member active PA v4 (`active.pt`) | [v14-weights.json](v14-weights.json) |
| `python download_weights.py --v12` | Frozen V12 C5 passive (`passive.pt`) + active PA v4 (`active.pt`) | [v12-weights.json](v12-weights.json) |
| `python download_weights.py --research c4 active` | Narrowband `c4.pt` + narrowband active core (accepts any subset of `c2 c3 c4 c4-gap active`) | [weights.json](weights.json) |
| `python download_weights.py` | Default UWB `0.5–4 GHz` passive checkpoint from the `v0.1.0` GitHub release | `v0.1.0` release `manifest.json` |
| `python download_weights.py --all` | All 10 original `v0.1.0` release checkpoints (including UWB hybrid PA active core) | `v0.1.0` release `manifest.json` |

**Offline / air-gapped installation:** Download the files directly from [Hugging Face (`Ravenqh/pixelpa`)](https://huggingface.co/Ravenqh/pixelpa) and place them in their exact relative paths:
- V14.4: `weights/v14/{lattice.pt, mesh1423.pt, mesh1424.pt, active.pt}` (calibration travels in `pixels_momentum/surrogate/v14/calibration.json`)
- V12: `weights/v12/{passive.pt, active.pt}`
- Research C2–C4: `weights/research/{c2.pt, c3.pt, c4.pt, c4-gap.pt}` and `weights/full_pa/full_pa_active_surrogate.pt`

---

## 2. First Predictions (V14.4 & Touchstone Export)

### Option A: V14.4 End-to-End PA Scoring & Microstrip Tuning (Recommended)

```sh
python download_weights.py --v14
python pixels_momentum/surrogate/predict_v14.py examples/v14_pure.npz pure.json
python pixels_momentum/surrogate/predict_v14.py examples/v14_hybrid.npz hybrid.json
python pixels_momentum/surrogate/predict_v14.py examples/v14_pure.npz tuned.json --tune 160
python pixels_momentum/surrogate/test_v14.py
```

See [V14.md](V14.md) for the full V14.4 input/output JSON schema, uncertainty intervals, Walsh local flips, and active learning acquisition (`v14.acquire.select`).

### Option B: Passive Two-Port Touchstone (`.s2p`) Export

```sh
python download_weights.py --research c4 active
python pixels_momentum/surrogate/predict_em.py examples/uwb_imn_mask.npy --checkpoint weights/research/c4.pt --out predicted_imn.s2p
```

The output is an 80-frequency (`0.5–12 GHz`), `50 Ω` Touchstone `.s2p` file in real/imaginary (`RI`) format containing `S11`, `S21`, `S12`, and `S22` (`S12` is reconstructed from `S21` by reciprocity). Pass `--device cuda` if CUDA-enabled PyTorch is installed.

---

## 3. Which Weights to Use

### V14.4 & V12 Release Ensembles

| Release | Passive Backbone | Active Core | Best For |
| --- | --- | --- | --- |
| **V14.4** (`--v14`) | 3 learned 64-node LC lattices (`lattice.pt`, `mesh1423.pt`, `mesh1424.pt`) | 5-member `FullPAActiveSurrogateV4Phys` (32 inputs, width 384, 5 residual blocks) | Primary narrowband scoring (2.20–2.70 GHz), hybrid 16-param microstrip tuning, calibrated joint intervals, OOD review & EHVI/D-optimal acquisition |
| **V12** (`--v12`) | 3 `CoordResNetV8C5` models trained with OMN PA sensitivity loss | Same 5-member PA v4 ensemble | Frozen baseline comparison and reproducing the documented Pair 12 ADS failure case ([V12.md](V12.md)) |

### C2, C3, C4 Narrowband Research Checkpoints (`--research`)

| Download name | Role | Spectral channels / head width / poles | Head dropout | Ensemble |
| --- | --- | --- | --- | --- |
| `c2` | V6 PA-aware baseline, useful for comparing system efficiency | 96 / 256 / 24 | 0.26 | 3 members, RMS-magnitude aggregation |
| `c3` | V6 band-edge EM selection, useful for comparing notch predictions | 96 / 256 / 24 | 0.26 | 3 members, RMS-magnitude aggregation |
| `c4` | V7 Compact EM-selected checkpoint used in the Step 8 independent search audit; supported by `design_narrowband.py` and `adapt_c4.py` | 96 / 160 / 28 | 0.25 | 3 members, complex mean |
| `c4-gap` | V7 Compact alternative selected with a training–validation gap penalty | 96 / 160 / 28 | 0.25 | 3 members, complex mean |
| `active` | Fixed-device active core shared by the C2–C4 narrowband GA searches | Residual MLP; combines fundamental and harmonic terminations | See checkpoint metadata | Member PA outputs are averaged |

The public model names are **PixelPA-C2**, **PixelPA-C3**, **PixelPA-C4**, and **PixelPA-C4-Gap**. Short download names map to `weights/research/<name>.pt` except `active`, which maps to `weights/full_pa/full_pa_active_surrogate.pt`. Use `python download_weights.py --research c2 c3 c4 c4-gap active` for the complete research set. Dropout applies during training only. Both C4 variants have 1,618,917 parameters per member, a rational-head Q ceiling of 110, and training seeds `2026`, `2027`, and `2028`. The designated C4 was evaluated with a 65-point dense band-edge auxiliary output during development; released Touchstone and GA commands use the 80-point output.

For the earlier `0.5–4 GHz` wideband hybrid PA route (`uwb_0p5_4g`), see [MODEL_CARD.md](../MODEL_CARD.md) and [ADS.md](ADS.md).

---

## 4. Data Formats & Contracts

- **Single mask (`.npy`, used by `predict_em.py` and `predict_v12.py`)**: Binary `uint8` array of shape `(8, 8)` (or `(N, 8, 8)` for `predict_v12.py`), values in `{0, 1}`.
- **Paired V14 batch (`.npz`, used by `predict_v14.py`)**:
  - `pixels`: shape `(2N, 8, 8)`, binary `{0, 1}`, alternating `[IMN_0, OMN_0, IMN_1, OMN_1, ...]`. Must satisfy V14 `standard_8x8_connected` rules (all 4 feed anchors `(3,0), (4,0), (3,7), (4,7)` set to `1`, single 4-connected copper component, zero diagonal pinches, non-blank, non-solid).
  - `tl` *(optional, hybrid mode)*: shape `(N, 16)`, float in millimeters (`mm`). Order: IMN before-mask, IMN after-mask, OMN before-mask, OMN after-mask; each 4-tuple is `[w_line, l_line, w_stub, l_stub]` with widths in `0.45–3.8 mm` and lengths in `0.2–14.0 mm`.
- **V14 JSON Output**: Contains `version`, `freq_ghz` (6 frequencies `2.2–2.7 GHz`), `curves` (`18` values per pair: 6 `PAE_avs` %, 6 `Pout` dBm, 6 `S11` dB), `metrics` (`[avg_PAE, min_PAE, min_Pout, worst_S11]`), `width` (joint half-intervals), `spread`, `risk`, `joint`, `ood`, `high_risk`, `shadow`, `decision` (always `"SEND_HB"`), and `tl_mm` when hybrid/tuned. In `--em-only` mode, returns `version`, `freq_hz` (`80`), and `s6` (`(M, 80, 6)`).

---

## 5. Electrical Interface & Reference Design

| Parameter | Value and interpretation |
| --- | --- |
| Layout | NumPy `uint8` or equivalent binary `8 × 8` mask, `1` = copper, `0` = empty. Left/right feed edges, centered on rows 3 and 4 (zero-based). |
| Stack-up | `RO4350B`, nominal 20 mil (`0.508 mm`), relative permittivity `3.66` ($\tan\delta = 0.0037$ in analytical microstrip cascades). Copper pixels `1.80 mm` wide, pitch `1.72 mm`, patch span `13.84 mm` excluding feeds. |
| Passive output | 80 uniform points, `0.5–12 GHz`; six real values per frequency in the order `Re/Im(S11)`, `Re/Im(S21)`, `Re/Im(S22)`. Reference impedance `50 Ω`. |
| Dense supervision | `2.00–3.60 GHz` in `25 MHz` increments, 65 points. AFS-derived labels available for 851/890 training layouts and 126/139 grouped validation layouts in the original C4 experiment. |
| Active device and DC supply | `CG2H40010F` at drain `28 V` and gate `−2.637330 V` in the narrowband verification netlist. The active core and associated stabilization network are specific to this setup. |
| System reference points | External generator available input power and load-delivered output power. Bias networks are cascaded before evaluating device terminations. Gate fundamental/second harmonic and drain fundamental/second/third harmonic enter the active core. |
| Narrowband benchmark | `29 dBm` available input, `2.2` through `2.7 GHz` in `100 MHz` steps. Mean `PAE_avs ≥ 58%`, minimum `PAE_avs ≥ 50%`, minimum `Pout ≥ 38.5 dBm` (and worst `S11 ≤ −7 dB` in V12/V14 full-spec screening). |
| Efficiency convention | `PAE_avs (%) = 100 × (delivered fundamental output power − available generator input power) / DC power`, using watts. The mean is the arithmetic mean over the supplied frequency list. |

Changing the transistor, substrate stack-up, feed geometry, bias network, or drive level requires new EM/HB validation before trusting surrogate predictions.

---

## 6. Acceptance Evidence

- **V14.4 Validation:** On 56 historical-core hybrid holdouts, worst-band S11 MAE improved from `0.371` to `0.166 dB` relative to V14.3, with `56/56` joint interval coverage. On 8 newly selected hybrid cores, S11 MAE improved from `0.432` to `0.201 dB` and `8/8` passed both 6-point and 11-point ADS HB sweeps. See [V14.md](V14.md) and [v14_validation.json](../benchmarks/v14_validation.json).
- **C4 Step 8 Blind Audit:** ADS converged on `30/30` candidate PAs and found `18` passes. The C4 EM-selected model had raw PAE curve MAE of `1.458` percentage points, versus `1.539` for C2 and `1.614` for C3 on the same designs. At `2.7 GHz` C4's raw MAE was `2.226` points versus `1.924` for C2. The C4 gated triage recorded `0` false releases among `6` automatic passes, `0` misses among `18` actual good designs, and `19/30` sent to HB. The two previously troublesome layouts (pairs 5 and 11) were sent to HB under this rule. These are simulation results for a selected candidate distribution; the public GA search CLI reports raw predictions, while the frozen audit rule and budget are a separate experiment. See the [independent audit](../benchmarks/step8_final_ads_verify_summary.json), [four-batch results](../benchmarks/step8_pooled_4batch_audit.json), and [frozen rules](../benchmarks/step8_frozen_all_rules_a65d9868.json).

---

## 7. Troubleshooting

| Issue | Cause & Resolution |
| --- | --- |
| `ValueError: Missing or changed file ...` when initializing V14 `Predictor()` | V14 verifies SHA-256 digests of `docs/v14-weights.json`, `pixels_momentum/surrogate/v14/calibration.json`, and all four `.pt` files in `weights/v14/`. Re-run `python download_weights.py --v14` and ensure registry/calibration files are unmodified. |
| `Choose a new output path` from `predict_v14.py` | `predict_v14.py` opens the output path exclusively (`"x"`) to prevent accidental overwrites. Specify a filename that does not yet exist. |
| `ValueError: Invalid mask i: [...]` in V14 | A mask violated `standard_8x8_connected` DRC rules (disconnected island, missing port anchor at rows 3–4 / cols 0 & 7, diagonal checkerboard pinch, blank, or all-1 solid). Inspect the reported `reason_codes`. |
| `ModuleNotFoundError: No module named 'v14'` in a custom script | Run with `PYTHONPATH=pixels_momentum/surrogate` or insert `pixels_momentum/surrogate` into `sys.path` before `from v14.model import Predictor`. |
| `Checksum or size mismatch` during `download_weights.py` | Transient network truncation or proxy interference. Re-run the downloader, or download the weights manually from [Hugging Face](https://huggingface.co/Ravenqh/pixelpa) into the paths listed in Section 1. |
| `CUDA is unavailable` | PyTorch CPU wheel is installed or no compatible GPU is visible. Omit `--device cuda` (all PixelPA inference models run fast on CPU) or install a CUDA-enabled PyTorch build. |
