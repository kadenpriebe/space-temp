"""Exact hit-count distribution for uniform random slots within each field."""

import argparse
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd


def distribution(fields):
    if fields.empty or fields.movie.duplicated().any():
        raise ValueError("One row per field required")
    mass = np.array([1.0])
    for row in fields.itertuples():
        n, a, k = int(row.eligible), int(row.available), int(row.slots)
        if not 0 <= a <= n or not 0 <= k <= n:
            raise ValueError("Counts outside the roster")
        choices = [comb(a, h) * comb(n - a, k - h) / comb(n, k) for h in range(k + 1)]
        mass = np.convolve(mass, choices)
    return pd.DataFrame(
        {
            "hits": range(len(mass)),
            "probability": mass,
            "at_least": np.cumsum(mass[::-1])[::-1],
        }
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data", type=Path, default=Path("results/night/slots-score/fields.csv")
    )
    p.add_argument("--out", type=Path, default=Path("runs/night/slot-random"))
    args = p.parse_args()
    data = pd.read_csv(args.data)
    rows = []
    for name, g in data.groupby("mode"):
        if (
            len(g) != 36
            or g.groupby("movie")[["eligible", "available", "slots"]]
            .nunique()
            .max()
            .max()
            != 1
        ):
            raise ValueError("Inconsistent field counts")
        f = g[g.method == "selected5"]
        table = distribution(f)
        if len(f) != 6 or not np.isclose(
            f.random.sum(), table.hits @ table.probability, atol=1e-7, rtol=0
        ):
            raise ValueError("Random expectation does not match")
        rows.append(table.assign(mode=name))
    args.out.mkdir(exist_ok=True, parents=True)
    pd.concat(rows).to_csv(
        args.out / "distribution.csv", index=False, float_format="%.10f"
    )


if __name__ == "__main__":
    main()
