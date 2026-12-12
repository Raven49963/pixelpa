"""Score PixelPA V14 masks on CPU, or tune split microstrip sections."""

import argparse
import json
from pathlib import Path

import numpy as np
from v14.model import F6_GHZ, VERSION, F, Predictor, spectrum, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="New JSON path")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--em-only", action="store_true")
    group.add_argument(
        "--tune",
        type=int,
        metavar="STEPS",
        help="Optimize 16 line/stub parameters from bare mask pairs",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    with np.load(args.input, allow_pickle=False) as src:
        pixels = src["pixels"]
        tl = src.get("tl")
    model = Predictor()
    if args.em_only:
        if tl is not None:
            parser.error("EM mode takes bare masks only")
        result = {"freq_hz": F, "s6": model.em(pixels)}
    else:
        if args.tune is not None:
            if args.tune < 1 or tl is not None or len(pixels) % 2:
                parser.error("Tuning requires a positive step count and bare mask pairs")
            from v14.hybrid import tune

            validate(pixels)
            tl = tune(model, spectrum(model.members, pixels).mean(0), steps=args.tune)
        result = model.predict(pixels, tl)
        result["freq_ghz"] = F6_GHZ
        if tl is not None:
            result["tl_mm"] = tl
    payload = json.dumps(
        dict(version=VERSION, **{k: v.tolist() for k, v in result.items()}),
        indent=2,
        allow_nan=False,
    )
    with args.output.open("x", encoding="utf8") as f:
        f.write(payload + "\n")


if __name__ == "__main__":
    main()
