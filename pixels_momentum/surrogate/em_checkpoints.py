"""Load portable passive S-parameter checkpoints without ADS dependencies."""
from pathlib import Path

import numpy as np
import torch

from train_surrogate import CoordResNetSurrogate
from train_surrogate_v4_cayley import CoordResNet2PortCayley
from train_surrogate_v4_rational import CoordResNetRationalSurrogate
from train_surrogate_v5_toporing import CoordResNetV5TopoRing


def load_em_family(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    freq_hz = np.asarray(ckpt["freq_hz"], dtype=np.float64)
    cls_name = ckpt.get("model_class", "")
    arch = int(ckpt.get("arch_version", 2))
    models = []
    for sd in ckpt["models_state_dict"]:
        if cls_name in {"CoordResNetV6PhysXAttn", "CoordResNetV7Compact"}:
            from research_em_v6 import CoordResNetV6PhysXAttn
            from research_em_v7 import CoordResNetV7Compact

            params = {k: ckpt[k] for k in ("grid_size", "head_hidden", "head_dropout", "num_poles", "spec_ch")}
            params["num_freqs"] = len(freq_hz)
            if cls_name == "CoordResNetV7Compact":
                m = CoordResNetV7Compact(**params, q_max=ckpt["q_max"]).to(device)
            else:
                m = CoordResNetV6PhysXAttn(**params).to(device)
        elif cls_name == "CoordResNetV5TopoRing" or "toporing" in ckpt_path.stem.lower():
            m = CoordResNetV5TopoRing(
                grid_size=int(ckpt["grid_size"]),
                num_freqs=len(freq_hz),
                head_hidden=int(ckpt["head_hidden"]),
                head_dropout=float(ckpt["head_dropout"]),
                num_poles=int(ckpt.get("num_poles", 20)),
            ).to(device)
        elif cls_name == "CoordResNet2PortCayley" or "cayley" in ckpt_path.stem.lower():
            m = CoordResNet2PortCayley(
                grid_size=int(ckpt["grid_size"]),
                num_freqs=len(freq_hz),
                head_hidden=int(ckpt["head_hidden"]),
                head_dropout=float(ckpt["head_dropout"]),
                num_poles=int(ckpt.get("num_poles", 14)),
            ).to(device)
        elif cls_name == "CoordResNetRationalSurrogate" or "rational" in ckpt_path.stem.lower():
            m = CoordResNetRationalSurrogate(
                grid_size=int(ckpt["grid_size"]),
                num_freqs=len(freq_hz),
                head_hidden=int(ckpt["head_hidden"]),
                head_dropout=float(ckpt["head_dropout"]),
                num_poles=int(ckpt.get("num_poles", 18)),
            ).to(device)
        else:
            m = CoordResNetSurrogate(
                grid_size=int(ckpt["grid_size"]),
                num_freqs=len(freq_hz),
                head_hidden=int(ckpt["head_hidden"]),
                head_dropout=float(ckpt["head_dropout"]),
                use_spectral_attn=bool(ckpt.get("use_spectral_attn", arch >= 3)),
            ).to(device)
        m.load_state_dict(sd)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models.append(m)
    return models, freq_hz


@torch.no_grad()
def predict_em_center(models, masks, device):
    """Return center and member spread using the checkpoint family's aggregation."""
    from research_em_v7 import CoordResNetV7Compact, predict_v7_ensemble_plain
    from loss_fidelity_utils import predict_ensemble_energy

    if isinstance(models[0], CoordResNetV7Compact):
        return predict_v7_ensemble_plain(models, masks, device)
    center, spread, _ = predict_ensemble_energy(models, torch.from_numpy(masks.astype(np.float32)))
    return center, spread
