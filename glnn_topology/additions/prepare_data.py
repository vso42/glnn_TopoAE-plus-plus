"""Download the three CPF datasets used in the GLNN comparison."""

import argparse
import hashlib
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


DATA_ROOT = Path(__file__).resolve().parents[2] / "data"
CPF_DATA = (
    "https://raw.githubusercontent.com/BUPT-GAMMA/CPF/"
    "389c01aaf238689ee7b1e5aba127842341e123b6/data/npz"
)
DATA_SHA256 = {
    "cora": "068e22d90c3849b4057dfb05851741428992af058efcd4e7ebb4186f3d581de2",
    "citeseer": "280278b21b434c047922e8389518861416fb3ad39389c27865ff0e6bbb0aaab7",
    "pubmed": "94c7448837e36aaaf55070bc5d098d7b79d2a49a28b52b5060151a73f04b67a0",
}


def verify(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{path} differs from the pinned CPF data")


def fetch(path, expected):
    if path.is_file():
        verify(path, expected)
        return

    stream = NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False)
    temporary = Path(stream.name)
    try:
        with stream, urlopen(f"{CPF_DATA}/{path.name}", timeout=60) as response:
            shutil.copyfileobj(response, stream)
        verify(temporary, expected)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    for dataset, expected in DATA_SHA256.items():
        path = args.data / f"{dataset}.npz"
        fetch(path, expected)
        print(f"Verified {path}")


if __name__ == "__main__":
    main()
