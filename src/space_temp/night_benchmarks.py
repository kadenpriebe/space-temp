"""Refit the original development candidates and check the generated scorecard."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from . import night_scorecard as scoring
from .night_replay import THREADS, compare

REFERENCE = Path("results/night")
PARALLEL = {"sequence", "policy", "learn", "graph", "range"}


def manifest():
    """Read the list from the verified reference, preserving the study order."""
    return {
        row["study"]: group
        for group, rows in scoring.scorecard(REFERENCE).items()
        for row in rows
    }


def command(study, group, data, destination, jobs):
    if jobs < 1:
        raise ValueError("Need at least one worker")
    parts = [sys.executable, "-m", "space_temp.night_" + study]
    if group == "forecast":
        if study == "time":
            data = data / "tracks"
        else:
            parts.extend(["--training", str(data / "tracks")])
            data = data / "perturbations"
    parts.extend(["--data", str(data), "--out", str(destination)])
    if study in PARALLEL:
        parts.extend(["--jobs", str(jobs)])
    return parts


def existing(reference, destination, reuse):
    """Resume only after an exact match. A mismatch never triggers a rewrite."""
    if not destination.exists():
        return False
    if not reuse:
        raise FileExistsError(
            f"{destination} exists. Choose a new output or use --reuse-matching."
        )
    compare(reference, destination)
    return True


def run(studies, requested, data, output, jobs, reuse):
    if output.resolve().is_relative_to(Path("results").resolve()):
        raise ValueError("Use a separate runs directory for newly generated scores")
    keys = list(dict.fromkeys(requested or studies))
    if not set(keys).issubset(studies):
        raise ValueError("Study outside the scorecard")
    env = {**os.environ, **dict.fromkeys(THREADS, "1")}
    matched = 0
    refit = 0
    for i, name in enumerate(keys, 1):
        target = output / name
        source = REFERENCE / name
        if existing(source, target, reuse):
            print(f"[{i}/{len(keys)}] {name} matched, reusing", flush=True)
        else:
            print(f"[{i}/{len(keys)}] fitting {name}", flush=True)
            # Keep a failed run for inspection, separate from the reference.
            subprocess.run(
                command(name, studies[name], data, target, jobs), check=True, env=env
            )
            refit += 1
        matched += compare(source, target)
    print(f"{len(keys)} studies matched ({refit} newly fit), {matched} study CSVs.")
    if set(keys) == set(studies):
        destination = output / "scorecard"
        tables = scoring.scorecard(output)
        if not existing(REFERENCE / "scorecard", destination, reuse):
            scoring.write(destination, tables)
        compare(REFERENCE / "scorecard", destination)
        for task, rows in tables.items():
            print(f"{task}   {sum(row['passed'] for row in rows)}/{len(rows)} passed")


def main():
    studies = manifest()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/night/benchmarks"))
    p.add_argument(
        "--jobs", type=int, default=1, help="Workers within a supported study"
    )
    p.add_argument(
        "--only",
        choices=tuple(studies),
        nargs="+",
        help="Study names. Default is the complete, CPU-intensive run.",
    )
    p.add_argument(
        "--reuse-matching",
        action="store_true",
        help="Skip an existing folder only if its CSVs match exactly",
    )
    args = p.parse_args()
    if args.jobs < 1:
        p.error("Need at least one worker")
    run(studies, args.only, args.data, args.out, args.jobs, args.reuse_matching)


if __name__ == "__main__":
    main()
