# ADS validation for PixelPA

The offline inference and hybrid surrogate search use only NumPy and PyTorch (plus Matplotlib for plots). The validation scripts expect the products and files below on the local machine.

- A licensed Keysight ADS installation and its bundled Python with `keysight.ads` and `keysight.edatoolbox`.
- Your authorized CG2H40010F packaged-device PDK.
- A separately obtained ADS-Bridge installation with the `bridge` module. The experiments used ADS-Bridge 2.3.5.
- A prepared Momentum run template and its ADS EM-state XML, configured with the geometry, port reference planes, and stack-up of the model card.

Set these paths in the shell before running ADS commands. PowerShell example:

```powershell
$env:RF_ADS_PYTHON = 'C:\path\to\ADS\tools\python\python.exe'
$env:RF_ADS_PDK_DIR = 'C:\path\to\your\CG2H40010F'
$env:RF_ADS_BRIDGE_DIR = 'C:\path\to\ads-bridge'
$env:RF_ADS_MOMENTUM_TEMPLATE_RUN = 'C:\path\to\prepared\Momentum\run'
$env:RF_ADS_MOMENTUM_TEMPLATE_XML = 'C:\path\to\emStateFile.xml'
python pixels_momentum/surrogate/uwb_0p5_4g/verify_uwb_0p5_4g_ads.py --work-dir design_run_local
```

Run the hybrid optimization first to populate `design_run_local`. The verifier uses the selected masks and hybrid component values, checks the netlists, exports GDS, evaluates the pixel networks in Momentum, and runs small-signal and HB simulations. Use a dedicated output directory for each design run. The existing scripts may recreate their generated ADS workspace.

For the narrowband chain, use `python pixels_momentum/surrogate/random_pa_v5_optimized.py --seeds 294959 --out-root narrowband_run`. This command samples a specification from the seed when the original spec file is absent. The published benchmark files identify the specifications and simulation settings used for the reported results.

The source includes training entry points for the passive and active ensembles. Review each script's `--help` for its inputs. The training scripts expect local Momentum `.npz` pairs or HB CSV sweeps. This release contains checkpoints, example masks, and benchmark summaries. Bring your own simulation and training data for a fresh training run.

Momentum covers the pixel matching cells in the benchmark. The hybrid lumped-element chain includes simplified parasitic models. The sub-500 MHz extension is a DC-anchored approximation. Verify low-frequency stability, explicit band edges, component tolerances, full-board coupling, and hardware performance for your own design.

