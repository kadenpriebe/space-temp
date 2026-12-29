"""Verify frozen EPIC pha-4 predictions before resolving any later CD signal."""

import argparse
import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_pha4 as lock

PREDICTIONS = "e7f6f5030dc5eb52a646c3615103b55ee5be905271e7c64ff812b9a432cc4bd3"
PREFIX = "b334324abe3cfb937bed52c1483c9a40b5eec8097cf820f4464b605e008188d9"
CONTROLS = ["persistence", "identity", "combined"]
PRIMARY = "unordered"
BOUNDS = [f"{c}_{side}" for c in CONTROLS for side in ("lower", "upper")]
COUNTS = ["forecast_n", "retained", "not_continuous", "nonfinite_target"]
MEANS = [*lock.METHODS, *BOUNDS]


def check(frame, audit):
    """Check the complete committed roster and prediction digests, including controls."""
    for table, expected in ((audit, PREFIX), (lock.fingerprint(frame), PREDICTIONS)):
        data = table.to_csv(index=False, lineterminator="\n").encode()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("EPIC pha-4 lock mismatch. Do not open outcomes.")


def open_after_check(frame, audit, path):
    check(frame, audit)
    lock.archive.verify(path)
    results = []
    with zipfile.ZipFile(path) as annotations:
        for movie, group in frame.groupby("movie", sort=True):
            cut = group.cutoff.iloc[0]
            later = lock.window(annotations, movie, cut + 1, cut + lock.worm.STEPS)
            results.append(lock.scoring.resolve(group, later))
    return pd.concat(results, ignore_index=True)


def errors(group):
    """Use one mask for all predictions, including the swapped history."""
    if group.movie.nunique() != 1 or group.cell.duplicated().any():
        raise ValueError("Expected distinct cells in one series")
    observed = group.status == "ok"
    if not np.array_equal(np.isfinite(group.future), observed):
        raise ValueError("Status and observed target disagree")
    if (
        (group.iqr <= 0).any()
        or group.iqr.nunique() != 1
        or group.center.nunique() != 1
    ):
        raise ValueError("Expected one valid cutoff scale")
    counts = {
        "forecast_n": len(group),
        "retained": int(observed.sum()),
        "not_continuous": int(group.status.eq("not_continuous").sum()),
        "nonfinite_target": int(group.status.eq("nonfinite_target").sum()),
    }
    if counts["forecast_n"] != sum(counts[c] for c in COUNTS[1:]):
        raise ValueError("Unexpected follow-up status")
    got = group[observed]
    target = (got.future - got.center) / got.iqr
    absolute = got[lock.METHODS].sub(target, axis=0).abs()
    bounds = {}
    for name in CONTROLS:
        measured = (absolute[name] - absolute[PRIMARY]).sum()
        # Triangle inequality on each missing identity, in the same cutoff units.
        gap = (group.loc[~observed, name] - group.loc[~observed, PRIMARY]).abs().sum()
        bounds[name + "_lower"] = (measured - gap) / len(group)
        bounds[name + "_upper"] = (measured + gap) / len(group)
    return {**counts, **absolute.mean().to_dict(), **bounds}


def average(rows):
    """Do not drop an unscorable movie or date from an average."""
    return {
        **rows[COUNTS].sum().to_dict(),
        **rows[MEANS].mean(skipna=False).to_dict(),
    }


def summary(dates):
    result = average(dates)
    result["dates"] = len(dates)
    result["series"] = dates.series.sum()
    result["joint_wins"] = int(
        (dates[CONTROLS].gt(dates[PRIMARY], axis=0).all(axis=1)).sum()
    )
    result["swap_wins"] = int((dates.swapped > dates[PRIMARY]).sum())
    for c in CONTROLS:
        result[c + "_gain_pct"] = (
            100 * (1 - result[PRIMARY] / result[c]) if result[c] > 0 else np.nan
        )
    return result


def decision(dates):
    if (
        dates.date.nunique() != 11
        or len(dates) != 11
        or dates.series.sum() != 12
        or dates.fusion.value_counts().to_dict() != {"promoter": 8, "protein": 3}
        or not np.isfinite(dates[lock.METHODS]).all().all()
        or (dates[CONTROLS].mean() <= 0).any()
    ):
        return {"outcome": "inconclusive"}
    result = summary(dates)
    groups = dates.groupby("fusion")[[*CONTROLS, PRIMARY]].mean()
    conditions = {
        "all_controls_5pct": all(result[PRIMARY] <= 0.95 * result[c] for c in CONTROLS),
        "nine_joint_wins": result["joint_wins"] >= 9,
        "both_fusions": bool(groups[CONTROLS].gt(groups[PRIMARY], axis=0).all().all()),
    }
    return {
        "outcome": "pass" if all(conditions.values()) else "miss",
        **conditions,
        "swap_higher_error": result["swapped"] > result[PRIMARY],
    }


def tables(scored, audit):
    metadata = audit.set_index("movie")
    entries = []
    for movie, group in scored.groupby("movie", sort=True):
        row = metadata.loc[movie]
        if len(group) != row.forecast_n or not group.date.eq(row.date).all():
            raise ValueError("Movie size or date changed")
        entries.append(
            {
                "movie": movie,
                "date": row.date,
                "strain": row.strain,
                "fusion": row.fusion,
                **errors(group),
            }
        )
    movies = pd.DataFrame(entries)
    records = []
    for date, group in movies.groupby("date", sort=True):
        if group.fusion.nunique() != 1 or group.strain.nunique() != 1:
            raise ValueError("Mixed constructs on one date")
        records.append(
            {
                "date": date,
                "fusion": group.fusion.iloc[0],
                "strain": group.strain.iloc[0],
                "series": len(group),
                **average(group),
            }
        )
    dates = pd.DataFrame(records)
    scopes = {
        "all": dates,
        "promoter": dates[dates.fusion == "promoter"],
        "protein": dates[dates.fusion == "protein"],
        "RW10062": dates[dates.strain == "RW10062"],
    }
    return {
        "movies": movies,
        "dates": dates,
        "summary": pd.DataFrame(
            [{"scope": k, **summary(v)} for k, v in scopes.items()]
        ),
        "omissions": pd.DataFrame(
            [{"omitted": d, **summary(dates[dates.date != d])} for d in dates.date]
        ),
        "decision": pd.DataFrame([decision(dates)]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    lock.arguments(parser)
    parser.add_argument("--out", type=Path, default=Path("runs/night/pha4-score"))
    args = parser.parse_args()
    frame, audit = lock.freeze(args.training, args.source_lock, args.archive)
    scored = open_after_check(frame, audit, args.archive)
    outputs = tables(scored, audit)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, values in outputs.items():
        values.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    print(
        outputs["summary"][
            ["scope", *CONTROLS, PRIMARY, "swapped", "joint_wins"]
        ].to_string(index=False)
    )
    print(outputs["decision"].to_string(index=False))


if __name__ == "__main__":
    main()
