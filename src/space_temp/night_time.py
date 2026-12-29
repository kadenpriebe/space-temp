"""Test a fixed robust correction for a fluorescent reporter four hours ahead."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import sweep_time
from .temporal.get_tracks import FILES

CUTOFFS = (0.5, 1.35)
PRIMARY = "robust_blend"
LIMITS = {"movie": 0.14148, "date": 0.15135}


def design(table, *, sparse=False):
    """Build a geometry-only and an expanded design, using observed values only."""
    depth = table["depth_pair" if sparse else "depth_mean"].to_numpy()
    geometry = np.column_stack([depth, table.gap_change])
    expanded = np.column_stack([geometry, table.change])
    if not sparse:
        # Dense mean includes both endpoints. Remove them for the interior contrast.
        n = sweep_time.CUTOFF + 1
        interior = n * (table.dense_mean - table.anchor) / (n - 2)
        expanded = np.column_stack([expanded, interior])
    if not np.isfinite(expanded).all():
        raise ValueError("Incomplete input features")
    return geometry, expanded


def adjust(x, query, errors, movie, strength):
    """Weighted ridge with a fixed, optional rule for downweighting large errors."""
    _, group, counts = np.unique(movie, return_inverse=True, return_counts=True)
    n_movies = len(counts)
    weights = 1.0 / (n_movies * counts[group])
    center = weights @ x
    sd = np.sqrt(weights @ (x - center) ** 2)
    sd[sd < 1e-10] = 1.0
    train = np.column_stack([np.ones(len(x)), (x - center) / sd])
    observed = np.column_stack([np.ones(len(query)), (query - center) / sd])
    penalty = 0.5 * np.eye(train.shape[1])
    mad = np.median(np.abs(errors - np.median(errors)))
    cutoff = max(1e-7, 1.4826 * mad * strength) if strength is not None else None
    steps = 1 if cutoff is None else 12
    w = weights
    for i in range(steps):
        gram = train.T @ (w[:, None] * train)
        beta = np.linalg.solve(gram + penalty, train.T @ (w * errors))
        if i + 1 < steps:
            err = np.abs(errors - train @ beta)
            w = weights * (cutoff / np.maximum(err, cutoff))
            # Retain equal influence for each movie, even with unequal track counts.
            w /= n_movies * np.bincount(group, weights=w)[group]
    return observed @ beta


def components(train, observed, *, sparse=False, ordinary=False):
    """Return the two predictions and their predeclared equal-weight average."""
    if train.empty or observed.empty:
        raise ValueError("Need training and test observations")
    if "future" in observed or set(train.movie) & set(observed.movie):
        raise ValueError("Remove test labels and keep movies disjoint")
    errors = (train.future - train.anchor).to_numpy()
    if not np.isfinite(errors).all() or not np.isfinite(observed.anchor).all():
        raise ValueError("Incomplete training labels or baseline readings")
    group = train.movie.to_numpy()
    anchor = observed.anchor.to_numpy()
    estimates = {}
    pairs = zip(
        design(train, sparse=sparse), design(observed, sparse=sparse), strict=True
    )
    for key, (x, query) in zip(("geometry", "expanded"), pairs, strict=True):
        corrections = [
            adjust(x, query, errors, group, strength)
            for strength in ((None,) if ordinary else CUTOFFS)
        ]
        estimates[key] = anchor + np.mean(corrections, axis=0)
    estimates["blend"] = (estimates["geometry"] + estimates["expanded"]) / 2
    return estimates


def forecast(train, observed):
    """Frozen primary forecast. Pass sweep_time.read_tracks rows as dataframes.

    The training dataframe needs the future column. Test rows must exclude it.
    This function never ranks candidates or fits a transform on test records.
    """
    return components(train, observed)["blend"]


def predictions(train, observed):
    """Preserve the old nested comparator and every fixed control."""
    estimates = {}
    for name, options in (
        ("robust", {}),
        ("ordinary", {"ordinary": True}),
        ("sparse_robust", {"sparse": True}),
    ):
        for key, value in components(train, observed, **options).items():
            estimates[f"{name}_{key}"] = value
    bank = sweep_time.predict(train, observed, individual=False)
    ranking = sweep_time.rank_candidates(train)
    estimates["nested_top4"] = np.mean([bank[k] for k in ranking[:4]], axis=0)
    for key in ("persistence", "anchor", "geometry"):
        estimates[key] = bank[key]
    return estimates


def evaluate(table):
    rows = []
    for holdout in LIMITS:
        for movie, test in table.groupby("movie"):
            train = table.loc[~table[holdout].isin(test[holdout])]
            forecasts = predictions(train, test.drop(columns="future"))
            target = test.future.to_numpy()
            for name, values in forecasts.items():
                error = values - target
                rows.append(
                    {
                        "holdout": holdout,
                        "movie": movie,
                        "train_n": len(train),
                        "test_n": len(test),
                        "model": name,
                        "mae": np.mean(np.abs(error)),
                        "rmse": np.sqrt(np.mean(error**2)),
                    }
                )
    folds = pd.DataFrame(rows)
    summary = folds.groupby(["holdout", "model"], as_index=False)[
        ["mae", "rmse"]
    ].mean()
    return summary, folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/tracks"))
    parser.add_argument("--out", type=Path, default=Path("runs/night/time"))
    args = parser.parse_args()
    table = pd.DataFrame(
        [row for name in FILES for row in sweep_time.read_tracks(args.data / name)]
    )
    summary, folds = evaluate(table)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, frame in (("summary", summary), ("folds", folds)):
        frame.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    print(summary.pivot(index="model", columns="holdout", values="mae").to_string())
    row = summary[summary.model == PRIMARY].set_index("holdout").mae
    passed = all(row[key] <= limit for key, limit in LIMITS.items())
    print(f"Both {PRIMARY} thresholds met: {passed}")


if __name__ == "__main__":
    main()
