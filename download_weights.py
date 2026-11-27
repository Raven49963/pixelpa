"""Download and verify RF ADS Surrogate checkpoints from GitHub Releases."""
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
    parser.add_argument("--all", action="store_true", help="Download all ten checkpoints")
    args = parser.parse_args()
    target = Path(__file__).resolve().parent / "pixels_momentum" / "surrogate"
    with urlopen(f"{RELEASE_URL}/manifest.json", timeout=45) as response:
        manifest = json.load(response)
    selected = manifest if args.all else [DEFAULT_PASSIVE]
    for name in selected:
        rel = PurePosixPath(name)
        if rel.is_absolute() or ".." in rel.parts or rel.suffix != ".pt":
            raise ValueError(f"Unexpected checkpoint name in manifest: {name}")
        path = target.joinpath(*rel.parts)
        expected = manifest[name]
        if matches(path, expected):
            print(f"Already verified: {name}", flush=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {name}", flush=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temporary_path = Path(tmp.name)
        try:
            with urlopen(f"{RELEASE_URL}/{quote(rel.name)}", timeout=90) as response, temporary_path.open("wb") as out:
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

