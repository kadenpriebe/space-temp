"""Reweight existing movie-level MAEs without reopening any recording."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CONDITIONS = ("ablation", "ablation_palbociclib")
GROUPS = {"prefix": "acquisition", "date": "session", "movie": "movie", "track": None}
LOSSES = ["persistence", "two"]


def compare(frame, condition, unit, omitted="none"):
    """Equalize group weights, or weight movie means by retained tracks."""
    key = GROUPS[unit]
    if key is None:
        n = int(frame.ok.sum())
        current, pair = np.average(frame[LOSSES], weights=frame.ok, axis=0)
    else:
        grouped = frame.groupby(key)[LOSSES].mean()
        n = len(grouped)
        current, pair = grouped.mean()
    return {
        "condition": condition,
        "unit": unit,
        "omitted_prefix": omitted,
        "units": n,
        "movies": len(frame),
        "retained": int(frame.ok.sum()),
        "persistence": current,
        "two": pair,
        "gain": current - pair,
        "reduction_pct": 100 * (1 - pair / current) if current > 0 else np.nan,
    }


def summarize(movies):
    """Use the same scored films in both primary conditions, excluding WKS220."""
    frame = movies[movies.condition.isin(CONDITIONS) & (movies.ok > 0)]
    if (
        set(frame.condition) != set(CONDITIONS)
        or not frame.movie.is_unique
        or frame[["movie", "acquisition", "session"]].isna().any().any()
        or not np.isfinite(frame[[*LOSSES, "ok"]]).all().all()
        or (frame[LOSSES] < 0).any().any()
        or (frame.ok % 1 != 0).any()
        or frame.acquisition.nunique() < 2
    ):
        raise ValueError("Expected distinct scored movies from both ablation groups")
    rows = []
    for condition, data in [("all", frame), *frame.groupby("condition")]:
        rows.extend(compare(data, condition, unit) for unit in GROUPS)
    for code in sorted(frame.acquisition.unique()):
        rows.append(compare(frame[frame.acquisition != code], "all", "prefix", code))
    return pd.DataFrame(rows)


def verify(summary, published):
    """Check published intact scores to the precision of two rounded CSVs."""
    reference = published.set_index("group")
    intact = summary[summary.omitted_prefix == "none"].set_index(["condition", "unit"])
    for condition, unit, group in [
        ("all", "prefix", "primary"),
        ("all", "date", "by_session"),
        *((name, "prefix", name) for name in CONDITIONS),
    ]:
        row = intact.loc[(condition, unit)]
        report = reference.loc[group]
        if (
            row.units != report.groups
            or row.movies != report.movies
            or row.retained != report.retained
            or not np.allclose(
                row[LOSSES].astype(float),
                report[LOSSES].astype(float),
                rtol=0,
                atol=1.1e-8,
            )
        ):
            raise ValueError(f"Cannot reproduce published {group} scores or counts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/night/holdout"))
    parser.add_argument("--out", type=Path, default=Path("runs/night/weighting"))
    args = parser.parse_args()
    table = summarize(pd.read_csv(args.input / "movies.csv"))
    verify(table, pd.read_csv(args.input / "summary.csv"))
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "summary.csv", index=False, float_format="%.8f")
    print(table.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
