"""Fetch and verify three public Kok et al. tracks without downloading the TIFFs."""

import argparse
import hashlib
import struct
import urllib.request
import zipfile
import zlib
from pathlib import Path

URL = "https://zenodo.org/api/records/21320892/files/KokZhengWntDifferentationTimer.zip/content"
PREFIX = "Tracked data/Axin2 and staining/"
# ZIP local header offset, compressed size and SHA-256 of each uncompressed file.
FILES = {
    "t20201111xy07.aut": (
        4956517990,
        197464,
        "ab5278e323405e2ce057ba1faee25c6522e7736bbfd96b2ec5730d2d195112ea",
    ),
    "t20201203xy30.aut": (
        4956715533,
        284768,
        "049511a087d72d4e7018a685e05361da374303a5258f501183d2099ac0447d19",
    ),
    "t20201203xy37.aut": (
        4957000380,
        317323,
        "fd8bd1efc0b3ebfd53849baeb112f28271eaf718076d6a1b742b7945b8b863e7",
    ),
}


def verify(name, content):
    if hashlib.sha256(content).hexdigest() != FILES[name][2]:
        raise ValueError(f"Checksum mismatch for {name}")


def fetch(archive=None):
    """Read the named files from a local ZIP or one byte range in the pinned release."""
    if archive is not None:
        with zipfile.ZipFile(archive) as source:
            return {name: source.read(PREFIX + name) for name in FILES}

    start, end = 4956517990, 4957330900
    request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(request, timeout=90) as response:
        span = response.headers.get("Content-Range", "")
        if response.status != 206 or not span.startswith(f"bytes {start}-{end}/"):
            raise ValueError(
                "Byte range unavailable. Pass a local Zenodo ZIP as the argument."
            )
        data = response.read(end - start + 1)
    if len(data) != end - start + 1:
        raise ValueError("Incomplete ZIP byte range")

    tracks = {}
    for name, (offset, size, _) in FILES.items():
        i = offset - start
        name_len, extra_len = struct.unpack_from("<HH", data, i + 26)
        filename = data[i + 30 : i + 30 + name_len].decode()
        if data[i : i + 4] != b"PK\x03\x04" or filename != PREFIX + name:
            raise ValueError(f"Unexpected archive layout for {name}")
        payload = i + 30 + name_len + extra_len
        tracks[name] = zlib.decompress(data[payload : payload + size], -15)
    return tracks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", nargs="?", type=Path, help="Optional local Zenodo ZIP"
    )
    parser.add_argument("--out", type=Path, default=Path("data/tracks"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for name, data in fetch(args.archive).items():
        verify(name, data)
        path = args.out / name
        if path.exists():
            if path.read_bytes() != data:
                raise FileExistsError(f"Will not overwrite {path}")
        else:
            path.write_bytes(data)
        print("Verified", path)


if __name__ == "__main__":
    main()
