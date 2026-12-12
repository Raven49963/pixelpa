# PixelPA

Surrogate-Assisted Inverse Design for RF Power Amplifiers

## V14.4.0 · LC lattice and hybrid matching

Score connected 8×8 IMN/OMN pairs or add 16 tunable microstrip dimensions at 29 dBm, 2.20–2.70 GHz. V14 replaces the V12 passive C5 ensemble with three learned LC lattices, retains the five active PA v4 networks and adds separate pure and hybrid corrections. On 56 historical-core holdouts, the hybrid correction reduced worst-band S11 MAE from 0.371 to 0.166 dB relative to V14.3. Every candidate still goes to ADS for verification.

[Architecture, commands and benchmarks](docs/V14.md) · [V14.4 weights](https://huggingface.co/Ravenqh/pixelpa/tree/v14.4.0/weights/v14)

## V12 stable inference release

Score a pair or batch of 8×8 input and output matching masks with the frozen C5 + L_OMN passive ensemble, active PA v4 ensemble and V12 six-frequency calibration. The release includes a reproducible ADS failure case and a CPU/CUDA command. Use V12 to shortlist candidates for Momentum and harmonic-balance verification. [V12 setup, parameters and evaluation](docs/V12.md) · [Versioned weights](https://huggingface.co/Ravenqh/pixelpa/tree/v12.0.0/weights/v12)

## C2, C3 and C4 narrowband release

Use the three-member passive ensembles with the CG2H40010F active core to search input/output matching masks. The [user guide and parameter reference](docs/USER_GUIDE.md) covers checkpoint selection, installation and Touchstone export. Follow the [inverse design guide](docs/INVERSE_DESIGN.md) for a design brief and a runnable search, and the [active learning guide](docs/ACTIVE_LEARNING.md) to label new layouts in ADS and adapt C4. Portable weights and checksums are on [Hugging Face](https://huggingface.co/Ravenqh/pixelpa/tree/main/weights/research).

A PyTorch workflow for designing pixelated RF matching networks and GaN power amplifiers. The passive ensemble predicts complex two-port S-parameters from an 8×8 copper mask. The active ensemble estimates large-signal behavior from frequency, input drive, and source/load reflection coefficients. A circuit cascade combines the predictions to rank designs before Keysight ADS Momentum and harmonic-balance (HB) verification.

## PixelPA in figures

![PixelPA C4 blind evaluation showing EM errors, PA efficiency and ADS review decisions](benchmarks/figures/c4-ads-verification.png)

At 29 dBm across six frequencies from 2.2 to 2.7 GHz, ADS harmonic balance confirmed 18 of 30 candidates met the PA targets. The C4 rule automatically accepted 6, routed 19 to HB and rejected 5. All 6 automatic acceptances met the targets in this batch.

[Explore the five full-resolution figures](docs/GALLERY.md) · [Read the per-design results](benchmarks/step8_final_ads_verify_summary.json)

## What you can do

- Predict reciprocal, passive two-port S-parameters and export a 50 Ω Touchstone file from a binary layout mask on CPU or CUDA.
- Screen narrowband PA layouts with loss-aware S-parameter ensembles, a bias-network cascade, and feasibility-first candidate selection.
- Search a 0.5–4 GHz hybrid design with pixelated matching sections, lumped elements, and a broadband bias network.
- Compare predictions with frozen-design, Momentum, and HB benchmarks. See [Model details](MODEL_CARD.md) and [ADS workflow](docs/ADS.md).

Browse the checkpoints, model card, and evaluation metrics on [Hugging Face](https://huggingface.co/Ravenqh/pixelpa).

## Quick start

Use Python 3.11 or 3.12. From the cloned repository, create and activate a virtual environment and install the dependencies.

```sh
git clone https://github.com/Raven49963/pixelpa.git
cd pixelpa
python -m pip install -r requirements.txt
```

Run the download helper to fetch the default passive checkpoint from the [v0.1.0 GitHub release](https://github.com/Raven49963/pixelpa/releases/tag/v0.1.0) and verify its SHA-256 hash. For a manual download, extract `rf-ads-surrogate-quickstart.zip` in the repository root. The checkpoints load with PyTorch's `weights_only=True` mode.

```sh
python download_weights.py
python pixels_momentum/surrogate/predict_em.py examples/uwb_imn_mask.npy --out predicted_imn.s2p
```

This loads the three-member UWB passive ensemble on CPU and writes 80 samples from 0.5 to 12 GHz. Use `--device cuda` for GPU inference or `--checkpoint PATH` to select another passive checkpoint. The model is most useful in the characterized design bands described in the model card.

An input mask is a NumPy array of shape `(8, 8)` containing zeros and ones. A one denotes copper. Port 1 is on the left and port 2 is on the right, with feeds centered on rows 3 and 4 (zero-based). Preserve port orientation when adapting a design. The supplied masks represent the IMN and OMN from the hybrid UWB demonstration.

## Optimize a hybrid PA

```sh
python download_weights.py --all
python pixels_momentum/surrogate/uwb_0p5_4g/design_uwb_0p5_4g_pa.py --out-dir design_run_local
```

This is a surrogate-only search. It writes the chosen masks, predicted S-parameters, hybrid component values, and predicted PA curves to the output directory. The script uses CUDA automatically if available. For independent electromagnetic and circuit checks, use the [ADS workflow](docs/ADS.md).

## Benchmark snapshot

| Evaluation | Result |
| --- | --- |
| Four frozen PA designs, old ensemble → loss-calibrated six-member center | PAE_avs MAE 2.806 → 1.476 percentage points, Pout MAE 0.382 → 0.099 dB |
| 0.5–4 GHz hybrid PA, 15 frequencies, surrogate vs. ADS | 1.674 pp PAE_avs, 0.195 dB Pout, 0.896 dB large-signal S11 MAE |
| Same hybrid PA, 141-point ADS sweep at 31.25 dBm drive | Worst large-signal S11 −10.15 dB, minimum output 39.24 dBm, minimum/mean PAE_avs 27.81%/44.35% |
| Three narrowband optimization cases, ADS acceptance | 0/3 met every hard requirement |

All results refer to simulation. Twenty-four points in the 141-point sweep were recovered with power continuation after the initial frequency sweep returned missing values. Aggregate error does not establish the accuracy of each band edge or high-Q resonance. See [benchmark data](benchmarks/) for the individual experiments.

## License

Project source and released checkpoints are available under [Apache-2.0](LICENSE). Keysight ADS, third-party PDKs, proprietary device model files, and ADS workspaces are separate dependencies. See [NOTICE](NOTICE).

