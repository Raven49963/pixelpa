# Inverse design of narrowband matching networks with PixelPA

Specify an electrical brief, then search paired input (IMN) and output (OMN) copper masks. The genetic algorithm repairs layout candidates, evaluates the passive and active ensembles, and ranks the predicted system response. Outputs from the command below are ready for independent EM and circuit verification.

## Write the brief

Specify the evaluation frequencies, generator available drive in dBm, minimum and average PAE_avs in percent, minimum delivered Pout in dBm and any required large-signal input reflection limit in dB. Decide whether acceptance applies only at the listed points or across a densely sampled band. Declare the substrate, device, port orientation and bias. The [reference parameters](USER_GUIDE.md) describe the supported hardware.

Example: optimize both masks on the reference hardware at 29 dBm from 2.2 to 2.7 GHz. Require at least 50% efficiency and 38.5 dBm output at every sampled frequency, and at least 58% mean efficiency. Retain candidates from multiple independent seeds for dense ADS review.

```sh
python download_weights.py --research c4 active
python pixels_momentum/surrogate/design_narrowband.py --checkpoint weights/research/c4.pt --active weights/full_pa/full_pa_active_surrogate.pt --freq-ghz 2.2 2.3 2.4 2.5 2.6 2.7 --drive-dbm 29 --min-pae 50 --avg-pae 58 --min-pout 38.5 --population 96 --generations 16 --seed 2026 --out design_run_c4_2026
```

| Search parameter | Default | Effect |
| --- | --- | --- |
| --freq-ghz | 2.2, 2.3, 2.4, 2.5, 2.6, 2.7 | Increasing list in GHz inside the narrowband range. A finer list changes the optimization objective. |
| --drive-dbm | 29.0 | Available generator power. Other drives need independent characterization. |
| --min-pae / --avg-pae | 50 / 58 | Lower bounds in percent across the chosen frequencies. |
| --min-pout | 38.5 | Lower bound in dBm at each point. |
| --max-s11 | omitted | Optional maximum large-signal S11 in dB, e.g. -8. Adding this requirement changes the audit specification. |
| --population / --generations | 96 / 16 | Number of IMN/OMN pairs and generations per independent run. Use 4 / 2 for a quick installation check. |
| --seed / --device | 2026 / cpu | RNG seed for layout creation; `cuda` enables supported GPU acceleration. |
| Selection | best fifth, minimum 2 | Feasible candidates rank first; the within-group score rewards mean and minimum efficiency and output power and penalizes shortfalls. Crossover uses a pixel mutation rate of 0.075. |

Each run writes `imn.npy`, `omn.npy` and `prediction.json` in a new output directory. The JSON includes all input parameters, predicted PAE_avs (%), Pout (dBm) and large-signal S11 (dB) at each frequency. When `predicted_meets_targets` is false, the saved pair is only the highest-ranked candidate found. Repeat with distinct seeds and output directories for alternative layouts. Use the same checkpoint in `predict_em.py` to export each mask to Touchstone.

## Close the loop in ADS

1. Use your licensed stack-up and Momentum template, preserve feed geometry and reference planes, and solve the two masks. Record the layout hashes and actual frequency axis.
2. Replace both predicted two-ports with their Momentum two-ports in the same PA circuit, preserving the bias, stabilization, harmonic loading, available drive and load. Run HB and retain convergence status per frequency.
3. Recompute the three thresholds from the HB curves. Check fine frequency spacing near 2.7 GHz and around transmission minima. If the brief includes S11, stability or manufacturing corners, verify those requirements separately.
4. Archive the predicted and simulated curves with the seed, weights checksum, geometry and ADS recipe. Add confirmed discrepancies to the next learning round following [active learning](ACTIVE_LEARNING.md).

The portable command searches one population per invocation and uses raw model scores. The published Step 8 audit used six seeds, 180 candidates per generation, 16 generations, topology diversity filters and a preregistered 22-elite/8-lower-frontier sample. Its acceptance rates describe that procedure. For ADS setup and the packaged hybrid example see [ADS integration](ADS.md).
