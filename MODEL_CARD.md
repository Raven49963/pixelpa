# PixelPA model card

## V14.4.0 · LC lattice and hybrid matching

Score connected 8×8 IMN/OMN pairs or add 16 tunable microstrip dimensions at 29 dBm, 2.20–2.70 GHz. V14 replaces the V12 passive C5 ensemble with three learned LC lattices, retains the five active PA v4 networks and adds separate pure and hybrid corrections. On 56 historical-core holdouts, the hybrid correction reduced worst-band S11 MAE from 0.371 to 0.166 dB relative to V14.3. Every candidate still goes to ADS for verification.

[Architecture, commands and benchmarks](docs/V14.md) · [V14.4 weights](https://huggingface.co/Ravenqh/pixelpa/tree/v14.4.0/weights/v14)

## C2, C3 and C4 narrowband release

Use the three-member passive ensembles with the CG2H40010F active core to search input/output matching masks. The [user guide and parameter reference](docs/USER_GUIDE.md) covers checkpoint selection, installation and Touchstone export. Follow the [inverse design guide](docs/INVERSE_DESIGN.md) for a design brief and a runnable search, and the [active learning guide](docs/ACTIVE_LEARNING.md) to label new layouts in ADS and adapt C4. Portable weights and checksums are on [Hugging Face](https://huggingface.co/Ravenqh/pixelpa/tree/main/weights/research).

## Model families

| Checkpoint | Purpose |
| --- | --- |
| `uwb_0p5_4g/surrogate_v5_uwb_0p5_4g.pt` | Primary passive model for 0.5–4 GHz hybrid PA screening |
| `surrogate_ensemble_v5_losscalib.pt`, `surrogate_ensemble_v3_losscalib.pt` | Narrowband passive center prediction, with explicit loss calibration |
| `surrogate_ensemble_v5_toporing.pt`, `surrogate_ensemble_v3_r3.pt`, `surrogate_ensemble_v4_rational.pt`, `surrogate_ensemble_v4_cayley.pt`, `surrogate_ensemble.pt` | Passive baselines and architecture-diverse ensemble members |
| `full_pa/full_pa_active_surrogate.pt` | Narrowband active core for the original stabilization circuit |
| `uwb_0p5_4g/full_pa_uwb_0p5_4g_surrogate.pt` | UWB active core for the frequency-selective stabilization circuit |

## Representation and training

The passive models were trained on simulated ADS Momentum data for 8×8 copper masks on nominal 20 mil RO4350B (relative permittivity 3.66), with 1.80 mm copper pixels, 1.72 mm pitch, and a 13.84 mm patch span excluding feeds. Layout symmetries are used with port-aware augmentation. The TopoRing variant uses topology features for enclosed regions and conductive paths, a residual encoder, and a shared-pole rational head with a learned residual. Loss calibration adds gain, efficiency, and post-bias complex reflection terms to the S-parameter objective.

Passive predictions have shape `(batch, 80, 6)` with channels `Re(S11), Im(S11), Re(S21), Im(S21), Re(S22), Im(S22)` on a uniform 0.5–12 GHz grid. The two-port is reciprocal, so S12 is reconstructed from S21. The ensemble aggregation combines a complex mean phase and RMS magnitude, with a passivity projection.

Active residual MLP ensembles were trained on HB source/load-pull simulation labels for a specific CG2H40010F device model and stabilization network. Inputs include frequency, available input power, source reflection at the fundamental and second harmonic, and load reflection at the first three harmonics. Outputs are delivered power, DC power, net input power, and complex input reflection. The circuit cascade maps active-core predictions onto external port metrics. PAE_avs uses generator available power at the system input when scored for a complete PA.

## Evaluation and limits

- UWB passive 60-mask held-out complex S-parameter MAE is 0.0336 in 0.5–4 GHz and 0.0699 in 3–4 GHz.
- UWB active-core test MAE is 0.3103 percentage points for PAE_avs and 0.0479 dB for delivered power across 1,597 randomly held-out HB operating points.
- UWB end-to-end PA MAE against Momentum + ADS HB is 1.674 percentage points for PAE_avs and 0.195 dB for Pout on one design with 15 evaluation frequencies.
- The checkpoints are tied to their geometry, stack-up, port definitions, bias, and stabilization circuits. High-order harmonic predictions and unseen layouts require independent validation. Passive projection controls the singular values of the discrete two-port samples. Broadband causality and hardware behavior require their own checks.
- All labels and benchmark references are simulated. The checkpoint registry includes file sizes, member counts, and SHA-256 hashes.

These are custom PyTorch checkpoints. Use the supplied model classes and CPU/CUDA inference script.

