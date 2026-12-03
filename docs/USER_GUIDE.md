# PixelPA user guide and model parameters

The passive network maps one binary copper mask to a reciprocal two-port. A complete PA design uses two masks, a fixed gate and drain bias-network cascade, and a separate active-core ensemble. Use the passive prediction for EM screening and the system prediction for ranking candidates. Final electrical acceptance uses Momentum and harmonic balance (HB).

## Install and run a first prediction

Use Python 3.11 or 3.12. Run these commands from a new checkout. CPU inference requires NumPy, PyTorch and Matplotlib. Installing the project dependencies and downloading model files require internet access. Subsequent inference works offline.

```sh
git clone https://github.com/Raven49963/pixelpa.git
cd pixelpa
python -m pip install -r requirements.txt
python download_weights.py --research c4 active
python pixels_momentum/surrogate/predict_em.py examples/uwb_imn_mask.npy --checkpoint weights/research/c4.pt --out predicted_imn.s2p
```

The example mask exercises the passive interface. The output is an 80-frequency 50-ohm Touchstone file. Inspect its header for units and real/imaginary format. At each frequency it contains S11, S21, S12 and S22. The reciprocal model reconstructs S12 from S21. For GPU inference install CUDA-enabled PyTorch and pass `--device cuda`. If a download fails its size or SHA-256 check, retry the downloader. The per-file release registry is [weights.json](weights.json).

## Which weights to use

| Download name | Role | Spectral channels / head width / poles | Head dropout | Ensemble |
| --- | --- | --- | --- | --- |
| c2 | V6 PA-aware baseline, useful for comparing system efficiency | 96 / 256 / 24 | 0.26 | 3 members, RMS-magnitude aggregation |
| c3 | V6 band-edge EM selection, useful for comparing notch predictions | 96 / 256 / 24 | 0.26 | 3 members, RMS-magnitude aggregation |
| c4 | V7 Compact EM-selected checkpoint used in the Step 8 independent search audit | 96 / 160 / 28 | 0.25 | 3 members, complex mean |
| c4-gap | V7 Compact alternative selected with a training–validation gap penalty | 96 / 160 / 28 | 0.25 | 3 members, complex mean |
| active | Fixed-device active core shared by the narrowband system searches | Residual MLP; combines fundamental and harmonic terminations | See checkpoint metadata | Member PA outputs are averaged |

The public model names are **PixelPA-C2**, **PixelPA-C3**, **PixelPA-C4** and **PixelPA-C4-Gap**. The short download names map to `weights/research/<name>.pt` except `active`, which maps to `weights/full_pa/full_pa_active_surrogate.pt`. Use `python download_weights.py --research c2 c3 c4 c4-gap active` for the complete set. Files load with PyTorch's restricted weights-only loader. Dropout applies in training. The two C4 variants have 1,618,917 parameters per member, a rational-head Q ceiling of 110 and training seeds 2026, 2027 and 2028. The designated C4 was evaluated with a 65-point dense band-edge auxiliary output during development. The released Touchstone and system-search commands use the 80-point output.

## Electrical interface and reference design

| Parameter | Value and interpretation |
| --- | --- |
| Layout | NumPy uint8 or equivalent binary 8 × 8 mask, 1 = copper, 0 = empty. Left/right feed edges, centered on rows 3 and 4 (zero-based). |
| Stack-up | RO4350B, nominal 20 mil (0.508 mm), relative permittivity 3.66. Copper pixels 1.80 mm wide, pitch 1.72 mm, patch span 13.84 mm excluding feeds. |
| Passive output | 80 uniform points, 0.5–12 GHz; six real values per frequency in the order Re/Im(S11), Re/Im(S21), Re/Im(S22). Reference impedance 50 Ω. |
| Dense supervision | 2.00–3.60 GHz in 25 MHz increments, 65 points. AFS-derived labels available for 851/890 training layouts and 126/139 grouped validation layouts in the original C4 experiment. |
| Active device and DC supply | CG2H40010F at drain 28 V and gate −2.637330 V in the narrowband verification netlist. The active core and associated stabilization network are specific to this setup. |
| System reference points | External generator available input power and load-delivered output power. Bias networks are cascaded before evaluating the device terminations. Gate fundamental/second harmonic and drain fundamental/second/third harmonic enter the active core. |
| Narrowband benchmark | 29 dBm available input, 2.2 through 2.7 GHz in 100 MHz steps. Mean PAE_avs ≥ 58%, minimum PAE_avs ≥ 50%, minimum Pout ≥ 38.5 dBm. |
| Efficiency convention | PAE_avs (%) = 100 × (delivered fundamental output power − available generator input power) / DC power, using watts. The mean is the arithmetic mean over the supplied frequency list. |

Changing the device, materials, feed geometry, bias or drive changes the evidence needed to use the model. For the previously published hybrid 0.5–4 GHz route use the original README and its own checkpoints.

## Acceptance evidence

In the Step 8 batch, ADS converged on 30/30 candidate PAs and found 18 passes. The C4 EM-selected model had raw PAE curve MAE of 1.458 percentage points, versus 1.539 for C2 and 1.614 for C3 on the same designs. At 2.7 GHz C4's raw MAE was 2.226 points versus 1.924 for C2. The C4 gated triage recorded 0 false releases among 6 automatic passes, 0 misses among 18 actual good designs and 19/30 sent to HB. The two previously troublesome layouts (pairs 5 and 11) were sent to HB under this rule. These are simulation results for a selected candidate distribution. The public search CLI reports raw predictions. The frozen audit rule, its gate and budget are a separate experiment. See the [independent audit](../benchmarks/step8_final_ads_verify_summary.json), [four-batch results](../benchmarks/step8_pooled_4batch_audit.json) and [frozen rules](../benchmarks/step8_frozen_all_rules_a65d9868.json).
