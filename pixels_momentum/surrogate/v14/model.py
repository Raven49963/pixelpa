"""Frozen CPU predictor. All operational decisions require HB review."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from pixelpa_v12_active import FullPAActiveSurrogateV4Phys, evaluate_pa_v4_from_s6

from .geometry_validation import GeometryValidator
from .lattice import Lattice
from .risk import (
    _d2_nn_hamming,
    _spectral_resonance_features,
    apply_v14_three_zone_gating,
)

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights/v14"
FILES_EM = [WEIGHTS / (k + ".pt") for k in ("lattice", "mesh1423", "mesh1424")]
F = np.linspace(0.5e9, 12e9, 80)
F6_GHZ = np.array([2.2, 2.3, 2.4, 2.5, 2.6, 2.7])
TARGET = [58.0, 50.0, 38.5, -7.0]
BASE = np.array([0.38, 0.70, 0.075, 0.16])
VERSION = "14.4.0"


def verify(path, digest):
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(
            f"Missing or changed file {path.name}. Restore the release and run python download_weights.py --v14."
        )


def metrics(curves):
    pae, po, s11 = np.split(np.asarray(curves, dtype=float), 3, axis=1)
    return np.column_stack([pae.mean(1), pae.min(1), po.min(1), s11.max(1)])


def passes(m):
    return ((m - TARGET) * [1, 1, 1, -1] >= 0).all(1)


def design_matrix(raw, features):
    # Moderate-dimensional inputs. No measured EM, labels or group IDs at inference.
    return np.column_stack(
        [raw, features[:, [0, 1, 2, 3, 7, 8, 10, 21, 22, 25, 27, 30, 34, 36, 37]]]
    ).astype(float)


def correct(raw, features, state):
    x = design_matrix(raw, features)
    z = np.clip((x - state["center"]) / state["span"], -3.0, 3.0)
    return raw + np.column_stack([np.ones(len(raw)), z]) @ state["coef"]


def scales(x, spread):
    if not np.isfinite(x).all() or not np.isfinite(spread).all() or (spread < 0).any():
        raise ValueError("Invalid sensitivity features")
    ratio = np.minimum(spread.astype(float), 1e6) / BASE
    resonance = np.maximum.reduce(
        [np.abs(x[:, 30]) / 4, np.abs(x[:, 36]) / 4, np.abs(x[:, 31]) / 16, np.abs(x[:, 41]) / 16]
    )
    penalty = np.log1p(np.minimum(resonance, 1e6))
    score = 0.80 * np.log1p(ratio) + 0.20 * penalty[:, None]
    scale = BASE * (0.75 + np.minimum(score, 2.5))
    return scale, score.max(1)


def gate(curves, x, spread, ood, q, threshold):
    if (
        not np.isfinite(curves).all()
        or not np.isfinite([q, threshold]).all()
        or min(q, threshold) <= 0
    ):
        raise ValueError("Invalid calibration")
    scale, score = scales(x, spread)
    width = q * scale
    m = metrics(curves)
    d = apply_v14_three_zone_gating(*m.T, *width.T, score, threshold, ood)
    return {
        "curves": curves,
        "metrics": m,
        "risk": scale[:, [1, 3]],
        "joint": score,
        "width": width,
        "spread": spread,
        "ood": ood,
        "high_risk": np.asarray(d["high_risk"]),
        "shadow": np.asarray(d["shadow_decision"]),
        "decision": np.full(len(x), "SEND_HB"),
    }


def features(raw, spread, tl):
    return np.column_stack([raw, metrics(raw), np.log1p(spread), tl])


def adjust(raw, spread, tl, policy):
    a = features(raw, spread, tl)
    x = np.clip((a - policy["center"]) / policy["span"], -3, 3)
    delta = np.column_stack([np.ones(len(a)), x]) @ policy["coef"]
    limit = np.repeat([2.0, 0.28, 1.25], 6)
    return raw + np.clip(delta, -limit, limit)


def sensitivity(old):
    # Keep the prior absolute floor for all four observables, including low-disagreement networks.
    w = old["width"].copy()
    w[:, 3] = np.maximum(w[:, 3], 0.55)
    return w


def apply(old, tl, state, threshold):
    c = adjust(old["curves"], old["spread"], tl, state["model"])
    m = metrics(c)
    g = (old["shadow"] == "AUTO_PASS").astype(int)
    w = sensitivity(old) * np.asarray(state["q"])[g, None]
    if not np.isfinite(m).all() or not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError("Nonfinite or invalid prediction")
    gate = apply_v14_three_zone_gating(*m.T, *w.T, old["joint"], threshold, old["ood"])
    shadow = np.array(gate["shadow_decision"])
    # No expanding the shortcut from post-selection calibration. Reject decisions need agreement too.
    shadow = np.where(shadow == old["shadow"], shadow, "SEND_HB")
    return dict(old, curves=c, metrics=m, width=w, shadow=shadow)


def load_meshes():
    members = []
    for j, path in enumerate(FILES_EM):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        net = Lattice(enhanced=j != 0).double().eval()
        net.load_state_dict(ck["state"], strict=True)
        members.append(net)
    return members


@torch.no_grad()
def spectrum(members, pixels, f=F):
    f = np.asarray(f, dtype=np.float64)
    if f.ndim != 1 or not len(f) or not np.isfinite(f).all() or f.min() < 5.0e8 or f.max() > 12e9:
        raise ValueError("Frequencies must be within the fitted 0.5-12 GHz grid")
    w = torch.from_numpy(f / 1e9)
    x = torch.as_tensor(np.ascontiguousarray(pixels), dtype=torch.float64)
    vals = torch.stack([torch.cat([net(a, w) for a in x.split(96)]) for net in members])
    if not torch.isfinite(vals).all():
        raise ValueError("Non-finite lattice spectrum")
    return vals.float()


def validate(masks):
    if masks.ndim != 3 or masks.shape[1:] != (8, 8) or not len(masks):
        raise ValueError("Expected [N,8,8] copper masks")
    check = GeometryValidator()
    for i, mask in enumerate(masks):
        report = check.validate(mask)
        if not report.valid:
            raise ValueError(f"Invalid mask {i}: {report.reason_codes}")


class Predictor:
    def __init__(self):
        if torch.get_num_threads() > 4:
            torch.set_num_threads(2)
        cal = HERE / "calibration.json"
        verify(cal, "883ab74f46a77037b9e283c22143760a49613f8d3f0d200021b579df95133cc9")
        bundle = json.loads(cal.read_text(encoding="utf8"))
        self.head = bundle["pure"]
        self.ref = np.asarray(self.head["ref"], np.uint8)
        self.policy = bundle["guard"]
        self.residual = bundle["hybrid"]
        registry = ROOT / "docs/v14-weights.json"
        verify(registry, "95ab9459bc92049b47ef9cd747c9cae21cbaf49f2ef6f8d2f48a1a145aa48ef2")
        for entry in json.loads(registry.read_text(encoding="utf8"))["models"].values():
            verify(ROOT / entry["file"], entry["sha256"])
        self.members = load_meshes()
        self.device = torch.device("cpu")
        ck = torch.load(WEIGHTS / "active.pt", map_location="cpu", weights_only=True)
        self.active = []
        for state in ck["models_state_dict"]:
            net = FullPAActiveSurrogateV4Phys(**ck["model_kwargs"])
            net.load_state_dict(state, strict=True)
            self.active.append(net.eval())

    def em(self, pixels, freq_hz=F):
        masks = np.asarray(pixels)
        validate(masks)
        return spectrum(self.members, masks, freq_hz).mean(0).numpy()

    @torch.no_grad()
    def pa(self, s):
        p = evaluate_pa_v4_from_s6(s[::2], s[1::2], self.active, F, self.device, F6_GHZ, 29.0)
        return np.column_stack([p[k + "_curve"] for k in ("pae", "pout", "s11")]).astype(float)

    def extract(self, masks):
        validate(masks)
        if len(masks) % 2:
            raise ValueError("Expected alternating IMN and OMN masks")
        members = spectrum(self.members, masks)
        s = members.mean(0)
        raw = self.pa(s)
        spread = members.std(0).numpy()
        cross = np.stack([metrics(self.pa(m)) for m in members]).std(0)
        freq = F / 1e9

        def u(side, lo, hi):
            return spread[side::2][:, (freq >= lo) & (freq <= hi)].mean((1, 2))

        h1, h5 = _d2_nn_hamming(masks, self.ref)
        fill = masks.mean((1, 2))
        ri, ro = [_spectral_resonance_features(s[j::2].numpy(), F) for j in (0, 1)]

        def mag(side, index):
            b = s[side::2, (freq >= 2.15) & (freq <= 2.75), index : index + 2]
            return torch.linalg.vector_norm(b, dim=-1).max(dim=1).values.numpy()

        ci, co = mag(0, 4), mag(1, 0)
        c = raw[:, :6]
        # Feature positions match the shared robust regression basis.
        cols = [
            u(0, 2.15, 2.75),
            u(1, 2.15, 2.75),
            u(0, 2.55, 3.3),
            u(1, 2.55, 3.3),
            u(0, 4.35, 5.45),
            u(1, 4.35, 5.45),
            u(1, 6.55, 8.15),
            *cross.T,
            fill[::2],
            fill[1::2],
            h1[::2],
            h1[1::2],
            h5[::2],
            h5[1::2],
            u(0, 6.55, 8.15),
            u(1, 9, 12),
            mag(0, 0),
            mag(1, 4),
            ci,
            co,
            1 / np.maximum(0.04, 1 - np.maximum(ci, co) ** 2),
            c.min(1),
            c[:, -1],
            raw[:, 6:12].min(1),
            raw[:, 12:].max(1),
            np.ptp(c, axis=1),
            np.ptp(raw[:, 12:], axis=1),
            ri["slope_max"],
            ri["curv_max"],
            ri["gd_max"],
            ri["min_s21_db"],
            ri["s21_2p7_db"],
            ri["notch_dist_2p7"],
            ro["slope_max"],
            c[:, :4].max(1) - c.min(1),
            ro["gd_max"],
            ro["min_s21_db"],
            c.argmin(1) / 5,
            ro["curv_max"],
        ]
        x = np.column_stack(cols).astype(np.float32)
        ood = ((fill < 0.15) | (fill > 0.85) | (h1 >= 14)).reshape(-1, 2).any(1)
        if not np.isfinite(x).all() or not np.isfinite(raw).all():
            raise ValueError("Invalid PA model response")
        return raw, x, ood

    def predict(self, pixels, tl_mm=None):
        px = np.asarray(pixels)
        raw, x, ood = self.extract(px)
        if tl_mm is None:
            curves = correct(raw, x, self.head["correction"])
            spread = x[:, 7:11]
            mode = "pure"
        else:
            from .hybrid import estimate

            curves, spread = estimate(self, px, tl_mm)
            mode = "split_tl"
        old = gate(curves, x, spread, ood, self.policy[mode], self.policy["threshold"])
        if tl_mm is None:
            return old
        return apply(old, np.asarray(tl_mm, np.float32), self.residual, self.policy["threshold"])
