"""
P0.3 Unified Layout Legality, Manufacturing DRC, and Structural OOD Validator.

Rejects blank/checkerboard/non-binary/disconnected/isolated-island/port-detached
masks with explicit machine-readable and human-readable reasons, and evaluates
D2-invariant structural OOD distance against the frozen training reference bank.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

ANCHORS = ((3, 0), (4, 0), (3, 7), (4, 7))
P1_ANCHORS = ((3, 0), (4, 0))
P2_ANCHORS = ((3, 7), (4, 7))


# Precompute 8 elements of D2/D4 dihedral symmetry valid for 8x8 symmetric centered horizontal ports:
# Actually horizontal pixel feeds have symmetry: identity, flipUD, flipLR, rot180 (D2 = 4 elements)!
def _d2_variants(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask, dtype=np.uint8)
    return np.stack([m, m[::-1, :], m[:, ::-1], m[::-1, ::-1]], axis=0)


@dataclass
class ValidationReport:
    valid: bool
    design_class: str
    reasons: list[str] = field(default_factory=list)
    reason_codes: list[str] = field(default_factory=list)
    ood_risk: str = "UNKNOWN"
    min_d2_hamming: int | None = None
    copper_fill_ratio: float | None = None
    diagonal_pinches: int = 0
    num_components: int = 0
    geom_drc: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "design_class": self.design_class,
            "reasons": self.reasons,
            "reason_codes": self.reason_codes,
            "ood_risk": self.ood_risk,
            "min_d2_hamming": self.min_d2_hamming,
            "copper_fill_ratio": self.copper_fill_ratio,
            "diagonal_pinches": self.diagonal_pinches,
            "num_components": self.num_components,
            "geom_drc": self.geom_drc,
        }


def count_diagonal_pinches(mask: np.ndarray) -> int:
    m = (mask > 0).astype(np.int32)
    a, b, c, d = m[:-1, :-1], m[:-1, 1:], m[1:, :-1], m[1:, 1:]
    return int(np.sum((a == d) & (b == c) & (a != b)))


def count_4_components(mask: np.ndarray) -> int:
    m = (mask > 0).astype(np.uint8)
    seen = np.zeros_like(m, dtype=bool)
    comps = 0
    for r in range(8):
        for c in range(8):
            if m[r, c] and not seen[r, c]:
                comps += 1
                q = deque([(r, c)])
                seen[r, c] = True
                while q:
                    cr, cc = q.popleft()
                    for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                        if 0 <= nr < 8 and 0 <= nc < 8 and m[nr, nc] and not seen[nr, nc]:
                            seen[nr, nc] = True
                            q.append((nr, nc))
    return comps


class GeometryValidator:
    """
    Configurable P0.3 Geometry & Manufacturing DRC Validator.

    Supported `design_class` values:
      - "standard_8x8_connected": strictly binary 8x8, all 4 port anchors ON, zero diagonal pinches,
        single 4-connected copper component (no isolated islands).
      - "capacitive_coupled": binary 8x8, at least 1 anchor ON at P1 & P2, zero diagonal pinches,
        allows up to `max_islands` disconnected components (>=1 capacitive gap allowed).
      - "open_stub_hybrid": binary 8x8, >=1 anchor ON at P1 & P2, zero diagonal pinches,
        all copper connected to P1-P2 path (no floating islands).
    """

    def __init__(
        self,
        design_class: str = "standard_8x8_connected",
        ref_masks: np.ndarray | None = None,
        min_trace_mm: float = 0.35,
        min_space_mm: float = 0.35,
        max_islands: int = 2,
    ):
        self.design_class = design_class
        self.min_trace_mm = float(min_trace_mm)
        self.min_space_mm = float(min_space_mm)
        self.max_islands = int(max_islands)
        self._ref_flat = None
        if ref_masks is not None and len(ref_masks) > 0:
            rm = (np.asarray(ref_masks, dtype=np.uint8) > 0).astype(np.uint8)
            self._ref_flat = rm.reshape(len(rm), 64)

    def _d2_min_hamming(self, mask: np.ndarray) -> int | None:
        if self._ref_flat is None:
            return None
        vars4 = _d2_variants(mask).reshape(4, 64)
        # XOR distance across 64 bits
        diffs = np.abs(
            self._ref_flat[None, :, :].astype(np.int16) - vars4[:, None, :].astype(np.int16)
        ).sum(axis=2)
        return int(diffs.min())

    def validate(self, mask: Any, tl8_or_rects: Any | None = None) -> ValidationReport:
        reasons: list[str] = []
        codes: list[str] = []

        # 1. Array conversion & shape check
        try:
            arr = np.asarray(mask)
        except (TypeError, ValueError) as exc:
            return ValidationReport(
                valid=False,
                design_class=self.design_class,
                reasons=[f"Mask cannot be converted to numpy array: {exc}"],
                reason_codes=["INVALID_ARRAY"],
                ood_risk="HIGH",
            )

        if arr.shape != (8, 8):
            return ValidationReport(
                valid=False,
                design_class=self.design_class,
                reasons=[f"Expected mask shape (8, 8), got {arr.shape}"],
                reason_codes=["INVALID_SHAPE"],
                ood_risk="HIGH",
            )

        # 2. Strict binary check (reject floats/NaN/2/-1)
        if np.issubdtype(arr.dtype, np.floating):
            if not np.all(np.isfinite(arr)) or not np.all((arr == 0.0) | (arr == 1.0)):
                reasons.append("Mask contains non-binary or non-finite values")
                codes.append("NON_BINARY_VALUES")
                return ValidationReport(
                    valid=False,
                    design_class=self.design_class,
                    reasons=reasons,
                    reason_codes=codes,
                    ood_risk="HIGH",
                )
        elif arr.dtype == np.bool_:
            pass
        elif np.issubdtype(arr.dtype, np.integer):
            if not np.all((arr == 0) | (arr == 1)):
                reasons.append("Mask integer values outside {0, 1}")
                codes.append("NON_BINARY_VALUES")
                return ValidationReport(
                    valid=False,
                    design_class=self.design_class,
                    reasons=reasons,
                    reason_codes=codes,
                    ood_risk="HIGH",
                )
        else:
            reasons.append(f"Unsupported mask dtype: {arr.dtype}")
            codes.append("UNSUPPORTED_DTYPE")
            return ValidationReport(
                valid=False,
                design_class=self.design_class,
                reasons=reasons,
                reason_codes=codes,
                ood_risk="HIGH",
            )

        m = arr.astype(np.uint8)
        fill = float(m.mean())
        if fill == 0.0:
            reasons.append("Blank mask (0/64 copper pixels)")
            codes.append("BLANK_MASK")
        elif m.sum() == 64:
            reasons.append(
                "Completely filled 8x8 solid block (zero topological degrees of freedom; high OOD)"
            )
            codes.append("FULL_SOLID_MASK")

        # 3. Port contact checks
        if self.design_class == "standard_8x8_connected":
            missing = [rc for rc in ANCHORS if m[rc] == 0]
            if missing:
                reasons.append(
                    f"Port feed anchor cells must be copper for full contact: missing {missing}"
                )
                codes.append("PORT_CONTACT_MISSING")
        else:
            if not any(m[rc] == 1 for rc in P1_ANCHORS):
                reasons.append(f"Port 1 has zero contacting copper pixels in {P1_ANCHORS}")
                codes.append("PORT1_DETACHED")
            if not any(m[rc] == 1 for rc in P2_ANCHORS):
                reasons.append(f"Port 2 has zero contacting copper pixels in {P2_ANCHORS}")
                codes.append("PORT2_DETACHED")

        # 4. Diagonal pinch check
        n_pinch = count_diagonal_pinches(m)
        if n_pinch > 0:
            reasons.append(
                f"Detected {n_pinch} diagonal-only 2x2 copper pinch(es) (high etch failure risk)"
            )
            codes.append("DIAGONAL_PINCH")

        # 5. 4-connectivity & isolated islands
        n_comp = count_4_components(m)
        if m.sum() > 0:
            if self.design_class in ("standard_8x8_connected", "open_stub_hybrid"):
                # Check both P1 and P2 belong to the SAME single connected component covering all copper
                if n_comp != 1:
                    reasons.append(
                        f"Disconnected copper / isolated islands detected ({n_comp} components, expected 1)"
                    )
                    codes.append("ISOLATED_COPPER_ISLAND")
                else:
                    # Also ensure P1 & P2 actually connected
                    seeds = [rc for rc in P1_ANCHORS if m[rc]]
                    if not seeds:
                        reasons.append("No path from Port 1")
                        codes.append("NO_P1_P2_PATH")
            elif self.design_class == "capacitive_coupled" and n_comp > self.max_islands:
                reasons.append(
                    f"Too many disconnected copper islands ({n_comp} > max {self.max_islands})"
                )
                codes.append("EXCESS_COPPER_ISLANDS")

        # 6. Physical TL / Rectangle DRC checks if provided
        geom_drc = None
        if tl8_or_rects is not None:
            if (
                isinstance(tl8_or_rects, (list, tuple, np.ndarray))
                and len(tl8_or_rects) in (8, 16)
                and not isinstance(tl8_or_rects[0], (list, tuple))
            ):
                vals = np.asarray(tl8_or_rects, dtype=np.float64)
                widths = vals[0::2]  # [w1, ws1, w2, ws2, ...]
                lengths = vals[1::2]
                min_w = float(np.min(widths))
                min_l = float(np.min(lengths))
                geom_drc = {"min_width_mm": min_w, "min_length_mm": min_l}
                if min_w < self.min_trace_mm:
                    reasons.append(
                        f"Microstrip width {min_w:.3f} mm < fab minimum {self.min_trace_mm:.3f} mm"
                    )
                    codes.append("MIN_TRACE_VIOLATION")
                if min_l < 0.20:
                    reasons.append(f"Microstrip segment length {min_l:.3f} mm < 0.200 mm minimum")
                    codes.append("MIN_LENGTH_VIOLATION")
            elif isinstance(tl8_or_rects, dict):
                min_w = tl8_or_rects.get("min_width_mm", 99.0)
                min_sp = tl8_or_rects.get("min_space_mm", 99.0)
                geom_drc = {"min_width_mm": min_w, "min_space_mm": min_sp}
                if min_w < self.min_trace_mm:
                    reasons.append(
                        f"Trace width {min_w:.3f} mm < fab minimum {self.min_trace_mm:.3f} mm"
                    )
                    codes.append("MIN_TRACE_VIOLATION")
                if min_sp < self.min_space_mm:
                    reasons.append(
                        f"Copper spacing {min_sp:.3f} mm < fab minimum {self.min_space_mm:.3f} mm"
                    )
                    codes.append("MIN_SPACE_VIOLATION")

        # 7. Structural OOD risk classification
        d2_min = self._d2_min_hamming(m)
        if fill < 0.15 or fill > 0.85:
            ood_risk = "HIGH"
        elif d2_min is not None:
            if d2_min >= 14:
                ood_risk = "HIGH"
            elif d2_min >= 8:
                ood_risk = "MEDIUM"
            else:
                ood_risk = "LOW"
        else:
            ood_risk = "LOW"

        return ValidationReport(
            valid=(len(reasons) == 0),
            design_class=self.design_class,
            reasons=reasons,
            reason_codes=codes,
            ood_risk=ood_risk,
            min_d2_hamming=d2_min,
            copper_fill_ratio=round(fill, 4),
            diagonal_pinches=n_pinch,
            num_components=n_comp,
            geom_drc=geom_drc,
        )
