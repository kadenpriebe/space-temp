"""Adapt the geometry correction's loss to the scale of training errors."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from . import night_curvature as base
from . import night_reliability as cohort
from . import night_time

PRIMARY = "robust"
SCALES = {"half": 0.5, PRIMARY: 1.0, "double": 2.0}
ORIGINAL = ("persistence", "two", "two_geometry", "curved")


def transition(errors, w):
    """Movie-weighted median absolute residual of the baseline, evaluated once."""
    if (
        not len(errors)
        or not np.isfinite(errors).all()
        or not (w > 0).all()
        or not np.isclose(w.sum(), 1)
    ):
        raise ValueError("Invalid training rows")
    order = np.argsort(np.abs(errors))
    index = np.searchsorted(np.cumsum(w[order]), 0.5 - 1e-12)
    return max(1e-6, abs(errors[order[index]]))


def solve(kernel, errors, w):
    return np.linalg.solve(kernel + np.diag(0.5 / w), errors)


def fit(kernel, errors, w, scale):
    """Iteratively reweight kernel ridge until the dual coefficients stabilize."""
    coef = solve(kernel, errors, w)
    for _ in range(500):
        residual = errors - kernel @ coef
        effective = w / np.hypot(1.0, residual / scale)
        new = solve(kernel, errors, effective)
        if np.max(np.abs(coef - new)) <= 1e-12:
            return new, effective.sum()
        coef = new
    raise ValueError("Pseudo-Huber iteration failed to converge")


def estimates(train, query):
    reference = base.estimates(train, query)
    groups = train.movie.to_numpy()
    unique, idx, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = 1.0 / (len(unique) * counts[idx])
    x = train[cohort.GEOMETRY].to_numpy()
    z = query[cohort.GEOMETRY].to_numpy()
    center = weights @ x
    spread = np.sqrt(weights @ (x - center) ** 2)
    spread[spread < 1e-10] = 1.0
    x = (x - center) / spread
    z = (z - center) / spread
    d = cdist(x, x, "sqeuclidean")
    q = cdist(z, x, "sqeuclidean")
    errors = (train.future - train.two).to_numpy()
    scale = transition(errors, weights)
    shuffled = errors.copy()
    rng = np.random.default_rng(5677)
    for key in unique:
        shuffled[groups == key] = rng.permutation(errors[groups == key])
    bag = {k: [] for k in (*SCALES, "constant", "shuffle", "squared")}
    for width, amplitude in base.SETTINGS:
        kernel = x @ x.T + 1 + amplitude * np.exp(-0.5 * d / width**2)
        lookup = z @ x.T + 1 + amplitude * np.exp(-0.5 * q / width**2)
        bag["squared"].append(lookup @ solve(kernel, errors, weights))
        for label, multiplier in SCALES.items():
            coef, total = fit(kernel, errors, weights, scale * multiplier)
            bag[label].append(lookup @ coef)
            if label == PRIMARY:
                bag["constant"].append(lookup @ solve(kernel, errors, weights * total))
        permuted, _ = fit(kernel, shuffled, weights, scale)
        bag["shuffle"].append(lookup @ permuted)
    result = {k: reference[k] for k in ORIGINAL}
    for name, values in bag.items():
        pred = reference["two"] + np.mean(values, axis=0)
        if name == "squared":
            if not np.allclose(pred, result["curved"], atol=1e-11, rtol=0):
                raise ValueError("Squared correction changed")
        else:
            result[name] = pred
    return result


def check(table, reference):
    columns = ["split", "movie", "model", "forecasts", "retained", "lost"]
    frozen = pd.read_csv(reference / "curvature/folds.csv")

    def previous(df):
        return df[df.model.isin(ORIGINAL)].set_index(columns).mae.sort_index()

    a, b = previous(frozen), previous(table)
    if not a.index.equals(b.index) or not np.allclose(a, b, atol=5.1e-9, rtol=0):
        raise ValueError("Previously published error changed")


def decision(summary):
    values = summary.pivot(
        index=["evaluation", "weight"], columns="model", values="mae"
    )
    rows = []
    for key, limit in list(night_time.LIMITS.items()) + [
        ("ablation_all", None),
        ("WKS220", None),
    ]:
        row = values.loc[(key, "movie" if limit is not None else "prefix")]
        ref = limit if limit is not None else min(row.two, row.persistence)
        rows.append(
            {
                "evaluation": key,
                "primary": row[PRIMARY],
                "threshold": ref,
                "vs_squared": row.curved - row[PRIMARY],
                "vs_constant": row.constant - row[PRIMARY],
                "passed": row[PRIMARY] <= ref
                if limit is not None
                else row[PRIMARY] < ref,
            }
        )
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", type=Path, default=Path("data/tracks"))
    p.add_argument("--data", type=Path, default=Path("data/perturbations"))
    p.add_argument("--out", type=Path, default=Path("runs/night/robust"))
    args = p.parse_args()
    root = Path("results/night")
    folds = cohort.folds(cohort.read(args.training, args.data), estimates)
    cohort.verify(folds, root, PRIMARY)
    check(folds, root)
    summary = cohort.summary(folds)
    goals = decision(summary)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, frame in [("folds", folds), ("summary", summary), ("decision", goals)]:
        frame.to_csv(args.out / (name + ".csv"), index=False, float_format="%.8f")
    print(goals.to_string(index=False))


if __name__ == "__main__":
    main()
