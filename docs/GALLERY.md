# PixelPA figure gallery

The original experiment plots below compare surrogate predictions with ADS simulations. Each caption identifies the model and operating conditions. Select a figure to open the full-resolution PNG.

## C4 independent design verification

[![Four panels comparing C2, C3 and C4 error, worst-frequency efficiency and false releases](../benchmarks/figures/c4-ads-verification.png)](../benchmarks/figures/c4-ads-verification.png)

The lower-left panel shows 30 candidate power amplifiers at 29 dBm over six frequencies from 2.2 to 2.7 GHz. ADS confirmed 18 met the targets. C4 automatically passed 6 and sent 19 to HB. The four-batch efficiency comparison above it covers 119 converged designs. [Independent batch](../benchmarks/step8_final_ads_verify_summary.json) · [Four-batch audit](../benchmarks/step8_pooled_4batch_audit.json)

## From copper masks to an RF prediction

[![Two 8 by 8 copper masks beside predicted and ADS-simulated S-parameters, efficiency and output power](../benchmarks/figures/v5-layout-and-pa.png)](../benchmarks/figures/v5-layout-and-pa.png)

In this earlier v5 example (seed 294959), the left and right masks form the input and output matching networks. Their copper fill is 28% and 47%, respectively. At 29.8 dBm over the sampled 2.125–2.750 GHz band, the PAE_avs mean absolute error against the full ADS simulation was 4.36 percentage points. The red curves labeled “Real” use ADS simulation as the reference.

## C2 band-edge failure analysis

[![C2 input and output network substitutions, dense sweeps around a transmission notch, and blind search decisions](../benchmarks/figures/c2-band-edge.png)](../benchmarks/figures/c2-band-edge.png)

At 2.7 GHz, C2 predicted 55.0% efficiency for pair 5. Substituting the Momentum input matching network alone brought the prediction to 39.0%, closer to the 34.2% HB result. The upper-right panel shows the input network approaching a deep transmission notch near 3.125 GHz.

## C3 at matched HB review budgets

[![C2 and C3 notch depth errors, false releases at fixed review budgets, and blind-set decisions](../benchmarks/figures/c3-review-budget.png)](../benchmarks/figures/c3-review-budget.png)

On this 30-candidate batch at 29 dBm and 2.2–2.7 GHz, reserving 12 places for HB and 6 for rejection left 12 automatic passes per model. One C2 pass and zero C3 passes failed the ADS targets. Under C3’s separately frozen decision rule, 17 of the 30 candidates went to HB. The two comparisons answer different questions about model ranking and review load.

## Hybrid wideband PA

[![Hybrid PA output power, efficiency, input match, power compression and the selected copper masks](../benchmarks/uwb_0p5_4g_signoff_report.png)](../benchmarks/uwb_0p5_4g_signoff_report.png)

This earlier hybrid lumped-element and pixel design spans 0.5–4.0 GHz. The bottom-right panel shows the two matching masks. The upper panels compare system output power, efficiency and input matching, while the lower-middle panel shows drive sweeps at three frequencies. [Wideband simulation record](../benchmarks/uwb_0p5_4g_signoff_report.json)
