"""Score the embryo forecasts only after verifying the committed predictions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_worm as lock

CONTROLS = ("persistence", "shrink")
METRICS = [*lock.METHODS, "shuffled"]
BOUNDS = [f"{name}_{side}" for name in CONTROLS for side in ("lower", "upper")]
COUNTS = ["forecasts", "retained", "not_continuous", "nonfinite_target"]


def resolve(group, followup):
    """Preserve all forecast rows. A daughter is never the same cell as its parent."""
    if (
        group.movie.nunique() != 1
        or group.cutoff.nunique() != 1
        or group.cell.duplicated().any()
    ):
        raise ValueError("Resolve one recording with unique cell names at one cutoff")
    cut = group.cutoff.iloc[0]
    target = cut + lock.STEPS
    if (
        not followup.frame.between(cut + 1, target).all()
        or followup.duplicated(["frame", "cell"]).any()
    ):
        raise ValueError("Invalid follow-up rows")
    cells = group.cell
    count = cells.map(followup.groupby("cell").size()).fillna(0)
    values = cells.map(followup.loc[followup.frame == target].set_index("cell").blot)
    continuous = count == lock.STEPS
    status = np.select(
        [~continuous, ~np.isfinite(values)],
        ["not_continuous", "nonfinite_target"],
        default="ok",
    )
    return group.assign(status=status, future=values.where(status == "ok"))


def open_after_check(predictions, folder, fingerprint):
    expected = pd.read_csv(fingerprint)
    if not lock.fingerprint(predictions).equals(expected):
        raise ValueError("Prediction fingerprint changed before scoring")
    if set(predictions.movie) != set(lock.FILES):
        raise ValueError("Expected all nine locked movies")
    scored = []
    for movie, group in predictions.groupby("movie", sort=True):
        cut = group.cutoff.iloc[0]
        followup = lock.rows(folder / f"CD{movie}.csv", cut + 1, cut + lock.STEPS)
        scored.append(resolve(group, followup))
    return pd.concat(scored, ignore_index=True)


def embryo(group):
    """Aggregate absolute errors. The shuffled control uses all eligible earlier values."""
    mask = group.status.eq("ok")
    if not np.array_equal(np.isfinite(group.future), mask):
        raise ValueError("Outcome missingness and status must agree")
    got = group[mask]
    if group.iqr.nunique() != 1 or group.movie.nunique() != 1:
        raise ValueError("Expected one cutoff scale per recording")
    row = {
        "movie": group.movie.iloc[0],
        "date": group.date.iloc[0],
        "forecasts": len(group),
        "retained": len(got),
        "not_continuous": int((group.status == "not_continuous").sum()),
        "nonfinite_target": int((group.status == "nonfinite_target").sum()),
    }
    if row["forecasts"] != sum(row[key] for key in COUNTS[1:]):
        raise ValueError("Unrecognized follow-up status")
    err = got[lock.METHODS].sub(got.future, axis=0).abs()
    losses = err.mean().to_dict()
    if len(got):
        choices = (
            got.persistence.to_numpy()[:, None] + group.older.to_numpy()[None, :]
        ) / 2
        losses["shuffled"] = np.abs(choices - got.future.to_numpy()[:, None]).mean()
    else:
        losses["shuffled"] = np.nan
    scale = group.iqr.iloc[0]
    for name in CONTROLS:
        gain = (err[name] - err.two).sum()
        uncertainty = (group.loc[~mask, name] - group.loc[~mask, "two"]).abs().sum()
        losses[name + "_lower"] = (gain - uncertainty) / len(group)
        losses[name + "_upper"] = (gain + uncertainty) / len(group)
    row.update({"raw_" + key: losses[key] for key in METRICS})
    row.update(
        {key: val / scale if scale > 0 else np.nan for key, val in losses.items()}
    )
    return row


def aggregate(frame):
    """Counts add. Scores are macro averages of equally weighted units."""
    values = [*METRICS, *BOUNDS, *("raw_" + k for k in METRICS)]
    return {
        **frame[COUNTS].sum().to_dict(),
        **frame[values].mean(skipna=False).to_dict(),
    }


def tables(scored):
    movies = pd.DataFrame(
        [embryo(sub) for _, sub in scored.groupby("movie", sort=True)]
    )
    dates = pd.DataFrame(
        [
            {"date": date, "movies": len(sub), **aggregate(sub)}
            for date, sub in movies.groupby("date", sort=True)
        ]
    )
    summary = aggregate(dates)
    wins = int((dates.two < dates[list(CONTROLS)].min(axis=1, skipna=False)).sum())
    valid = (
        len(movies) == 9
        and len(dates) == 5
        and np.isfinite(dates[METRICS]).all().all()
        and all(summary[k] > 0 for k in CONTROLS)
    )
    result = "inconclusive"
    if valid:
        passed = wins >= 4 and all(
            summary["two"] <= 0.95 * summary[k] for k in CONTROLS
        )
        result = "pass" if passed else "miss"
    overall = pd.DataFrame(
        [
            {
                "decision": result,
                "dates": len(dates),
                "movies": len(movies),
                "dates_beating_both": wins,
                **summary,
            }
        ]
    )
    return {"movies": movies, "dates": dates, "summary": overall}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/worm"))
    parser.add_argument(
        "--lock", type=Path, default=Path("results/night/worm/predictions.csv")
    )
    parser.add_argument("--out", type=Path, default=Path("runs/night/worm-score"))
    args = parser.parse_args()
    records, _ = lock.forecasts(args.data)
    scored = open_after_check(records, args.data, args.lock)
    results = tables(scored)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in results.items():
        table.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    print(results["summary"].T.to_string(header=False))


if __name__ == "__main__":
    main()
