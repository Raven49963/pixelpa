# Active learning for PixelPA with Momentum and HB labels

Use new simulations to improve the regions that matter to your design. The expensive label is a Momentum two-port or a verified HB curve. The model predicts and proposes candidates between labeling rounds. The local adaptation command below updates a copy of C4 using your EM labels; ADS jobs and model promotion are separate steps.

## Run one learning round

1. **Freeze a baseline.** Record the baseline checkpoint hash, stack-up, frequency array in Hz, bias circuit, ADS/PDK versions, active-core checkpoint, convergence rule and electrical targets. Keep independent development, calibration and final test families. Preserve the previous production checkpoint and its exact rule when comparing releases.
2. **Propose layouts.** Run the inverse search with several seeds and unique output directories. Include high-ranked candidates, threshold cases, diverse families and difficult responses such as steep IMN attenuation near 2.7 GHz. Include some ordinary or randomly drawn layouts to measure sampling bias. Record all selected candidates before solving.
3. **Acquire independent labels.** Solve each layout in Momentum. Export the 80-point complex two-port and the 65-point 2.00–3.60 GHz auxiliary sweep. Keep the actual frequency axes and hashes. Use dense full-wave spot checks for high-Q responses when the auxiliary sweep comes from an AFS fit. Run HB for paired networks to label the system response and record every non-converged case.
4. **Build the training and validation archives.** Mix new labeled families with representative prior training examples. Keep a PA pair and related layouts in the same split. Use minimum pixel Hamming distance over identity and horizontal, vertical and combined flips. The adaptation CLI rejects training/validation pairs less than seven pixels apart. Keep your calibration and blind sets outside both archives, and check them against the original training inventory where available. Save the selections so a rerun has the same membership.
5. **Adapt, score and decide.** Adapt a copy with the command below. Compare its raw, per-frequency EM and PA predictions against the baseline on untouched families. Keep the baseline if the candidate misses the engineering criteria. A changed checkpoint requires a new rule fitted on the assigned development/calibration sets and a fresh blind audit before automatic release.

### NumPy input schema

Each of the two `.npz` archives uses the following keys. Values must be finite; retain invalid jobs in a separate status ledger so failure counts are reproducible.

| Key | Shape | Units / representation |
| --- | --- | --- |
| pixels | (N, 8, 8) | Binary copper masks |
| freq_hz | (80,) | Canonical passive grid from 0.5 to 12 GHz |
| s6 | (N, 80, 6) | Linear real/imaginary components of S11, S21 and S22 |
| dense_freq_hz | (65,) | 2.00 to 3.60 GHz in 25 MHz increments |
| dense_s6 | (N, 65, 6) | Same channel order from the labeled dense sweep |

```sh
python download_weights.py --research c4
python pixels_momentum/surrogate/adapt_c4.py --checkpoint weights/research/c4.pt --train my_train.npz --validation my_validation.npz --out my_c4_round1.pt --epochs 10 --batch-size 32 --lr 0.0001 --seed 2026
python pixels_momentum/surrogate/predict_em.py examples/uwb_imn_mask.npy --checkpoint my_c4_round1.pt --out round1_imn.s2p
```

The portable recipe fine-tunes each member with AdamW (weight decay 0.03), gradient clipping at norm 2, and a full-grid Smooth L1 objective plus 0.28 times the dense-grid objective (beta 0.04 on both). Each member starts from its published weights. Its best validation epoch competes with epoch zero; the output may retain the initial member. Run with `--device cuda` to use a GPU. This recipe needs local labeled archives. It is a lightweight adaptation path. The original C4 experiment used 890 training layouts, 825 topology families, three seeds, 110 epochs, batch 64, initial learning rate 0.0013, eight warm-up epochs and additional pin-plane, notch-depth and signed-bias objectives. The original full training corpus and licensed ADS workspaces are external to this release.

## Acceptance record for each round

Report raw and bias-corrected efficiency MAE separately in percentage points, worst-frequency error, notch depth and frequency error, and S21 error in dB. Compare train and family-held validation error. For triage record false releases / automatically passed, missed good / truly good, and sent to HB / all designs, with sample counts and confidence intervals. Compare policies at the same HB budget as well as at their deployed thresholds. A reduction in mean error can coexist with a deep missed notch. Archive failures, uncertainty and ranking by seed, including the historical pair 5 and pair 11 regression cases.

The original frozen calibration file had 32 designs, 31 converged and 16 passed. Its SHA-256 starts with `a65d9868d975`. Preserve the file and its per-design status when reproducing that audit. The [frozen numerical rules](../benchmarks/step8_frozen_all_rules_a65d9868.json) and [audit metrics](../benchmarks/step8_final_ads_verify_summary.json) document the published result; calibrate against your own independent labels after fine-tuning.
