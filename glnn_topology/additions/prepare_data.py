import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


DATA_ROOT = Path(__file__).resolve().parents[2] / "data"
CPF_DATA = (
    "https://raw.githubusercontent.com/BUPT-GAMMA/CPF/"
    "389c01aaf238689ee7b1e5aba127842341e123b6/data/npz"
)
DATASETS = ("cora", "citeseer", "pubmed")
POSITION_DATASETS = (*DATASETS, "a-computer", "a-photo")
CPF_FILENAMES = {
    "a-computer.npz": "amazon_electronics_computers.npz",
    "a-photo.npz": "amazon_electronics_photo.npz",
}


def fetch(path):
    if path.is_file():
        return

    stream = NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False)
    temporary = Path(stream.name)
    filename = CPF_FILENAMES.get(path.name, path.name)
    try:
        with stream, urlopen(f"{CPF_DATA}/{filename}", timeout=60) as response:
            stream.write(response.read())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Download the pinned CPF datasets used in the GLNN comparisons.")
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--position", action="store_true", help="Fetch all five datasets for the position-code comparison")
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    datasets = POSITION_DATASETS if args.position else DATASETS
    for dataset in datasets:
        path = args.data / f"{dataset}.npz"
        fetch(path)
        print(path)


if __name__ == "__main__":
    main()
