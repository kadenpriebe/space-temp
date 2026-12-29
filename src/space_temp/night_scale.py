"""Predict fractional errors of a two-reading organoid brightness forecast."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_curvature as base
from . import night_reliability as cohort
from . import night_time
from .night_robust import ORIGINAL, check

PRIMARY = "proportional"
FLOOR = 0.1


def scale(anchor):
    """The scale is set by each track's observed two-reading mean."""
    observed = np.asarray(anchor, dtype=float)
    if not np.isfinite(observed).all():
        raise ValueError("Missing anchor")
    return np.maximum(observed, FLOOR)


def estimates(train, query):
    """Reuse curvature's exact kernels, penalty, weighting and within-movie shuffle."""
    reference = base.estimates(train, query)
    output = {name: reference[name] for name in ORIGINAL}
    anchor = reference["two"]
    source = scale(train.two)
    target = scale(anchor)
    errors = (train.future - train.two).to_numpy()

    def correction(divisor):
        # Give the existing additive estimator a zero baseline so its output is
        # just the fitted correction. Neither geometry covariate changes.
        return base.estimates(
            train.assign(two=0.0, future=errors / divisor),
            query.assign(two=0.0),
        )

    fractional = correction(source)
    partial = correction(np.sqrt(source))
    delta = fractional[base.PRIMARY]
    output[PRIMARY] = anchor + target * delta
    output["square_root"] = anchor + np.sqrt(target) * partial[base.PRIMARY]
    output["train_only"] = anchor + delta
    output["predict_only"] = anchor + target * (reference[base.PRIMARY] - anchor)
    output["shuffled"] = anchor + target * fractional["shuffled"]
    return output


def floor_counts(data):
    """Count tracks once, before any training splits or repeated forecasts."""
    flags = data[["movie", "condition"]].copy()
    flags["forecasts"] = 1
    flags["floored"] = data.two.lt(FLOOR)
    flags["retained"] = data.future.notna()
    flags["retained_floored"] = flags.retained & flags.floored
    return flags.groupby(["movie", "condition"], as_index=False).sum()


def summarize(folds):
    """Keep the original comparisons and show each transfer group by movie and track."""
    main = cohort.summary(folds)
    transfer = folds[folds.split.eq("transfer")]
    extra = []
    for (wks, model), rows in transfer.groupby([transfer.prefix.eq("WKS220"), "model"]):
        group = "WKS220" if wks else "ablation_all"
        # The earlier summary already includes retained-track weighting for ablation.
        for weight in ["movie", "retained"] if wks else ["movie"]:
            extra.append(
                {
                    "evaluation": group,
                    "weight": weight,
                    "model": model,
                    "movies": len(rows),
                    "forecasts": rows.forecasts.sum(),
                    "retained": rows.retained.sum(),
                    "lost": rows.lost.sum(),
                    "mae": np.average(
                        rows.mae,
                        weights=rows.retained if weight == "retained" else None,
                    ),
                }
            )
    return pd.concat([main, pd.DataFrame(extra)], ignore_index=True)


def decision(summary):
    errors = summary.pivot(
        index=["evaluation", "weight"], columns="model", values="mae"
    )
    rows = []
    for key in (*night_time.LIMITS, "ablation_all", "WKS220"):
        original = key in night_time.LIMITS
        weight = "movie" if original else "prefix"
        row = errors.loc[(key, weight)]
        target = night_time.LIMITS[key] if original else min(row.two, row.persistence)
        rows.append(
            {
                "evaluation": key,
                "weight": weight,
                "primary": row[PRIMARY],
                "threshold": target,
                "vs_curved": row.curved - row[PRIMARY],
                "vs_current": row.persistence - row[PRIMARY],
                "vs_two": row.two - row[PRIMARY],
                "passed": row[PRIMARY] <= target if original else row[PRIMARY] < target,
            }
        )
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", type=Path, default=Path("data/tracks"))
    p.add_argument("--data", type=Path, default=Path("data/perturbations"))
    p.add_argument("--out", type=Path, default=Path("runs/night/scale"))
    args = p.parse_args()
    data = cohort.read(args.training, args.data)
    folds = cohort.folds(data, estimates)
    root = Path("results/night")
    cohort.verify(folds, root, PRIMARY)
    check(folds, root)
    summary = summarize(folds)
    goals = decision(summary)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, frame in [
        ("folds", folds),
        ("summary", summary),
        ("decision", goals),
        ("floors", floor_counts(data)),
    ]:
        frame.to_csv(args.out / (name + ".csv"), index=False, float_format="%.8f")
    print(goals.to_string(index=False))


if __name__ == "__main__":
    main()
