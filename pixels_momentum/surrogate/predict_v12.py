"""Score one pair or a batch of paired 8x8 matching networks with frozen PixelPA V12."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from pixelpa_v12_active import FullPAActiveSurrogateV4Phys, evaluate_pa_v4_from_s6
from pixelpa_v12_em import CoordResNetV8C5
from research_em_v7 import predict_v7_ensemble_plain


HERE = Path(__file__).resolve().parent
FREQ_GHZ = [2.2, 2.3, 2.4, 2.5, 2.6, 2.7]


def load_ensemble(path, model_class, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    models = []
    for state in checkpoint["models_state_dict"]:
        model = model_class(**checkpoint["model_kwargs"])
        model.load_state_dict(state)
        models.append(model.eval().to(device))
    return models, checkpoint.get("freq_hz")


def read_masks(path):
    masks = np.load(path, allow_pickle=False)
    if masks.shape == (8, 8):
        masks = masks[None]
    if masks.ndim != 3 or masks.shape[1:] != (8, 8) or not len(masks):
        raise ValueError(f"{path}: expected (8, 8) or (N, 8, 8) with N > 0")
    if not np.isin(masks, [0, 1]).all():
        raise ValueError(f"{path}: masks must be binary")
    return masks


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("imn", type=Path)
    parser.add_argument("omn", type=Path)
    parser.add_argument("--weights", type=Path, default=HERE.parents[1] / "weights" / "v12")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    imn, omn = read_masks(args.imn), read_masks(args.omn)
    if len(imn) != len(omn):
        parser.error("IMN and OMN must contain the same number of designs")
    device = torch.device(args.device)
    passive, freq_hz = load_ensemble(args.weights / "passive.pt", CoordResNetV8C5, device)
    active, _ = load_ensemble(args.weights / "active.pt", FullPAActiveSurrogateV4Phys, device)
    si, _ = predict_v7_ensemble_plain(passive, imn, device)
    so, _ = predict_v7_ensemble_plain(passive, omn, device)
    raw = evaluate_pa_v4_from_s6(si, so, active, freq_hz.numpy(), device, FREQ_GHZ, 29.0)
    cal = json.loads((HERE / "v12_calibration.json").read_text(encoding="utf-8"))
    results = []
    for i in range(len(imn)):
        pae = raw["pae_curve"][i] + np.array(cal["bias_pae_f"])
        pout = raw["pout_curve"][i] + np.array(cal["bias_pout_f"])
        s11 = raw["s11_curve"][i] + np.array(cal["bias_s11_f"])
        results.append(dict(index=i, pae_avs_pct=pae.tolist(), pout_dbm=pout.tolist(),
                            s11_ls_db=s11.tolist(), avg_pae_pct=float(pae.mean()),
                            min_pae_pct=float(pae.min()), min_pout_dbm=float(pout.min()),
                            worst_s11_db=float(s11.max())))
    report = dict(version="v12.0.0", frequency_ghz=FREQ_GHZ, pavs_dbm=29.0, designs=results)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
