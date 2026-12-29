"""Fetch and verify the public spatial benchmark inputs."""

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MANIFESTS = ("SHA256SUMS", "EXTERNAL-SHA256SUMS")


def manifest():
    records = {}
    for filename in MANIFESTS:
        for line in Path(__file__).with_name(filename).read_text().splitlines():
            digest, name = line.split()
            if Path(name).name != name or name in records:
                raise ValueError(f"Invalid release file name {name}")
            records[name] = digest
    return records


def source(name):
    if name == "stonsil.tar":
        return "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE304nnn/GSE304749/suppl/GSE304749_RAW.tar"
    if name.endswith(".h5ad"):
        acc = name.split("_")[0]
        return f"https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM8195nnn/{acc}/suppl/{name}"
    return (
        "https://raw.githubusercontent.com/coskunlab/scSpaMet/main/notebooks/fcs_unscaled/"
        + name
    )


def verify_file(path, digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(
                f"SHA-256 mismatch for {path.name}. Inspect the public release before continuing."
            )


def verify_dataset(folder):
    for name, digest in manifest().items():
        path = folder / name
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {name}. Run space-temp-fetch --data {folder} first."
            )
        verify_file(path, digest)


def fetch(path, digest):
    if path.exists():
        verify_file(path, digest)
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        candidate = Path(tmp) / path.name
        with (
            urllib.request.urlopen(source(path.name), timeout=150) as response,
            candidate.open("wb") as out,
        ):
            shutil.copyfileobj(response, out)
        verify_file(candidate, digest)
        candidate.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Check the local files without using a network connection",
    )
    args = parser.parse_args()
    if args.verify_only:
        verify_dataset(args.data)
    else:
        args.data.mkdir(exist_ok=True, parents=True)

        def retrieve(record):
            name, digest = record
            fetch(args.data / name, digest)
            print(f"Verified {name}")

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(retrieve, manifest().items()))
    print(f"Verified all {len(manifest())} inputs in {args.data}")


if __name__ == "__main__":
    main()
