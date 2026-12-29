"""Test whether distance from training examples identifies unreliable corrections."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from . import night_curvature as curved
from . import night_reliability as cohort
from . import night_time

PRIMARY = "local_weight"


def distance_ratio(train, query):
    """Divide the third-neighbor distance by a training-only reference radius."""
    if (
        "future" in query
        or len(train) < 4
        or query.movie.nunique() != 1
        or set(train.movie) & set(query.movie)
    ):
        raise ValueError(
            "Need separate movies, no query outcomes and four training tracks"
        )
    x = train[cohort.GEOMETRY].to_numpy()
    z = query[cohort.GEOMETRY].to_numpy()
    if not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError("Invalid geometry")
    _, idx, counts = np.unique(train.movie, return_inverse=True, return_counts=True)
    w = 1 / (len(counts) * counts[idx])
    center = w @ x
    scale = np.sqrt(w @ (x - center) ** 2)
    scale[scale < 1e-10] = 1.0
    x = (x - center) / scale
    z = (z - center) / scale
    within = cdist(x, x)
    np.fill_diagonal(within, np.inf)
    radius = np.quantile(np.partition(within, 2, axis=1)[:, 2], 0.90)
    return np.partition(cdist(z, x), 2, axis=1)[:, 2] / max(radius, 1e-8)


def estimates(train, query):
    ratio = distance_ratio(train, query)
    old = curved.estimates(train, query)
    keep = ("persistence", "two", "two_geometry", "curved")
    result = {k: old[k] for k in keep}
    anchor = old["two"]
    correction = old["curved"] - anchor
    weight = np.maximum(1.0, ratio) ** (-2)
    result[PRIMARY] = anchor + weight * correction
    result["movie_weight"] = anchor + weight.mean() * correction
    result["rotated"] = anchor + np.roll(weight, 1) * correction
    result["hard_cutoff"] = anchor + (ratio <= 1) * correction
    return result, weight


def fit(data):
    """Join future availability to the weights only after predicting a complete field."""
    audit = []

    def predict(train, query):
        result, weights = estimates(train, query)
        audit.append((query.index, weights))
        return result

    folds = cohort.folds(data, predict)
    groups = folds[folds.model.eq(PRIMARY)]
    if not data.index.is_unique:
        raise ValueError("Ambiguous track identifiers")
    rows = []
    for row, (index, weights) in zip(groups.itertuples(), audit, strict=True):
        part = data.loc[index]
        complete = part.future.notna().to_numpy()
        if (
            set(part.movie) != {row.movie}
            or len(part) != row.forecasts
            or complete.sum() != row.retained
        ):
            raise ValueError("Track roster changed")
        reduced = weights < 1
        rows.append(
            {
                "split": row.split,
                "movie": row.movie,
                "condition": row.condition,
                "prefix": row.prefix,
                "forecasts": len(part),
                "retained": int(complete.sum()),
                "reduced": int(reduced.sum()),
                "reduced_retained": int((reduced & complete).sum()),
                "mean_weight": weights.mean(),
                "retained_mean_weight": weights[complete].mean(),
            }
        )
    return folds, pd.DataFrame(rows)


def verify(folds, reference):
    cohort.verify(folds, reference, PRIMARY)
    earlier = pd.read_csv(reference / "curvature/folds.csv")

    def baseline(table):
        simple = table[table.model.eq("curved")]
        return simple.set_index(
            ["split", "movie", "retained"], verify_integrity=True
        ).mae.sort_index()

    old, new = baseline(earlier), baseline(folds)
    if not old.index.equals(new.index) or not np.allclose(
        old, new, atol=5.1e-9, rtol=0
    ):
        raise ValueError("Original correction changed")


def decisions(summary):
    wide = summary.pivot(index=["evaluation", "weight"], columns="model", values="mae")
    result = {
        s: wide.loc[(s, "movie"), PRIMARY] <= lim
        for s, lim in night_time.LIMITS.items()
    }
    for study in ("ablation_all", "WKS220"):
        row = wide.loc[(study, "prefix")]
        for base in ("curved", "two", "movie_weight"):
            result[study + "_vs_" + base] = row[PRIMARY] < row[base]
    return pd.DataFrame([result])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", type=Path, default=Path("data/tracks"))
    p.add_argument("--data", type=Path, default=Path("data/perturbations"))
    p.add_argument("--out", type=Path, default=Path("runs/night/support"))
    args = p.parse_args()
    folds, audit = fit(cohort.read(args.training, args.data))
    verify(folds, Path("results/night"))
    summary = cohort.summary(folds)
    tables = {
        "folds": folds,
        "summary": summary,
        "weights": audit,
        "decision": decisions(summary),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for k, table in tables.items():
        table.to_csv(args.out / f"{k}.csv", index=False, float_format="%.8f")
    print(tables["decision"].to_string(index=False))


if __name__ == "__main__":
    main()
