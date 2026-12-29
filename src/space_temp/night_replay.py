"""Replay the three-slot study from the two public Teague movies, then compare CSVs."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

STAGES = (
    "teague",
    "slots",
    "slots-score",
    "slot-random",
    "burst",
    "burst-score",
    "members",
    "reverse",
    "reverse-score",
    "agreement",
    "capacity",
    "yield",
    "yield-score",
)
THREADS = (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def compare(reference, destination):
    def files(folder):
        return {p.name: p for p in folder.glob("*.csv")}

    previous, replay = files(reference), files(destination)
    if not previous or previous.keys() != replay.keys():
        raise ValueError(
            f"{reference.name} file set changed: {sorted(previous.keys() ^ replay.keys())}"
        )
    for name in previous:
        if previous[name].read_bytes() != replay[name].read_bytes():
            raise ValueError(f"Replay differs from {previous[name]}")
    return len(previous)


def command(stage, source, temporary):
    if stage not in STAGES:
        raise ValueError("Unexpected replay stage")
    module = "slots" if stage == "slots-score" else stage.replace("-", "_")
    data = temporary / "slots-score/fields.csv" if stage == "slot-random" else source
    result = [
        sys.executable,
        "-m",
        "space_temp.night_" + module,
        "--data",
        str(data),
        "--out",
        str(temporary / stage),
    ]
    if stage == "slots-score":
        result.append("--score")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/teague"),
        help="Cache for the two pinned .mat files. Missing files will be downloaded.",
    )
    args = parser.parse_args()
    source = Path("results/night")
    if not all((source / s).is_dir() for s in STAGES):
        parser.error("Run from the repository root with the original result folders")
    env = {**os.environ, **dict.fromkeys(THREADS, "1")}
    count = 0
    with tempfile.TemporaryDirectory(prefix="space-temp-replay-") as temp:
        work = Path(temp)
        for i, stage in enumerate(STAGES, 1):
            print(f"[{i}/{len(STAGES)}] {stage}", flush=True)
            run = subprocess.run(
                command(stage, args.data, work),
                env=env,
                check=False,
                stdout=subprocess.PIPE,
                text=True,
            )
            if run.returncode:
                print(run.stdout, file=sys.stderr)
                raise SystemExit(run.returncode)
            count += compare(source / stage, work / stage)
    print(f"{count} CSV files matched the published results byte for byte.")


if __name__ == "__main__":
    main()
