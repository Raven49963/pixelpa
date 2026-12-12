"""Download and verify PixelPA checkpoints from pinned release sources."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import urlopen

RELEASE_URL = "https://github.com/Raven49963/pixelpa/releases/download/v0.1.0"
DEFAULT_PASSIVE = "uwb_0p5_4g/surrogate_v5_uwb_0p5_4g.pt"


def matches(path, expected):
    if not path.is_file() or path.stat().st_size != expected["bytes"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected["sha256"]


def main():
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--v14", action="store_true", help="Download V14.4 LC and active ensembles")
    group.add_argument("--v12", action="store_true", help="Download the frozen V12 passive and active ensembles")
    group.add_argument("--all", action="store_true", help="Download the ten original release checkpoints")
    group.add_argument("--research", nargs="+", choices=["c2", "c3", "c4", "c4-gap", "active"],
                       help="Download named narrowband models to weights/ under the checkout")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if args.research or args.v12 or args.v14:
        registry = "v14-weights.json" if args.v14 else "v12-weights.json" if args.v12 else "weights.json"
        bundle = json.loads((root / "docs" / registry).read_text(encoding="utf-8"))
        base_url = f"https://huggingface.co/{bundle['repository']}/resolve/{bundle['revision']}"
        target = root
        selected = bundle["models"] if args.v12 or args.v14 else dict.fromkeys(args.research)
        entries = [(bundle["models"][k]["file"], bundle["models"][k]) for k in selected]
    else:
        target = root / "pixels_momentum" / "surrogate"
        base_url = RELEASE_URL
        with urlopen(f"{RELEASE_URL}/manifest.json", timeout=45) as response:
            manifest = json.load(response)
        selected = manifest if args.all else [DEFAULT_PASSIVE]
        entries = [(name, manifest[name]) for name in selected]
    for name, expected in entries:
        rel = PurePosixPath(name)
        if rel.is_absolute() or ".." in rel.parts or rel.suffix != ".pt":
            raise ValueError(f"Unexpected checkpoint name in manifest: {name}")
        remote_name = name if args.research or args.v12 or args.v14 else rel.name
        path = target.joinpath(*rel.parts)
        if matches(path, expected):
            print(f"Already verified: {name}", flush=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {name}", flush=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temporary_path = Path(tmp.name)
        try:
            with urlopen(f"{base_url}/{quote(remote_name)}", timeout=90) as response, temporary_path.open("wb") as out:
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
            if not matches(temporary_path, expected):
                raise ValueError(f"Checksum or size mismatch for {name}")
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
        print(f"Verified: {name}", flush=True)


if __name__ == "__main__":
    main()
