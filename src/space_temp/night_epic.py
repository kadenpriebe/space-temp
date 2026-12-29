"""Verify the public EPIC bulk CD annotation archive before any analysis."""

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

URL = "https://epic.gs.washington.edu/downloads/zipped_CD_Files.zip"
SHA256 = "52015788daf133b320efb17b360aa93c988bfbd12b8d27ce3657cf989ca2d163"
DEFAULT = Path("data/EPIC-2011.zip")


def verify(path):
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != SHA256:
            raise ValueError(
                "EPIC archive checksum mismatch. Check the source release."
            )


def fetch(path: Path = DEFAULT):
    """Verify existing files. Create a new path only for a verified download."""
    path = Path(path)
    if path.exists():
        verify(path)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        candidate = Path(temp) / "archive.zip"
        with (
            urllib.request.urlopen(URL, timeout=240) as response,
            candidate.open("xb") as handle,
        ):
            shutil.copyfileobj(response, handle)
        verify(candidate)
        try:
            path.hardlink_to(candidate)
        except FileExistsError:
            verify(path)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT)
    args = p.parse_args()
    print("Verified", fetch(args.data))


if __name__ == "__main__":
    main()
