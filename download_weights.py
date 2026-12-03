"""Download and verify RF ADS Surrogate checkpoints from pinned release sources."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import urlopen

RELEASE_URL = "https://github.com/Raven49963/rf-ads-surrogate/releases/download/v0.1.0"
DEFAULT_PASSIVE = "uwb_0p5_4g/surrogate_v5_uwb_0p5_4g.pt"


def matches(path, expected):
    if not path.is_file() or path.stat().st_size != expected["bytes"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected["sha256"]


def main():
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="Download the ten original release checkpoints")
    group.add_argument("--research", nargs="+", choices=["c2", "c3", "c4", "c4-gap", "active"],
                       help="Download named narrowband models to weights/ under the checkout")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if args.research:
        bundle = json.loads((root / "docs" / "weights.json").read_text(encoding="utf-8"))
        base_url = "https://huggingface.co/Ravenqh/rf-ads-surrogate/resolve/" + bundle["revision"]
        target = root
        entries = [(bundle["models"][k]["file"], bundle["models"][k]) for k in dict.fromkeys(args.research)]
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
        remote_name = name if args.research else rel.name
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

