"""A fixed nonlinear correction to the average of two live organoid readings."""

import argparse
import itertools
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from . import night_reliability as cohort
from . import night_time

SETTINGS = tuple(itertools.product((0.75, 1.5, 3.0), (0.25, 1.0, 4.0)))
PRIMARY = "curved"


def estimates(train, query):
    if "future" in query or set(train.movie) & set(query.movie):
        raise ValueError("Test labels or movie overlap")
    if train.empty or train.future.isna().any():
        raise ValueError("Missing training data")
    groups = train.movie.to_numpy()
    _, idx, counts = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1 / (len(counts) * counts[idx])
    x = train[cohort.GEOMETRY].to_numpy()
    z = query[cohort.GEOMETRY].to_numpy()
    center = w @ x
    spread = np.sqrt(w @ (x - center) ** 2)
    spread[spread < 1e-10] = 1.0
    x = (x - center) / spread
    z = (z - center) / spread
    anchor = query.two.to_numpy()
    delta = (train.future - train.two).to_numpy()
    rng = np.random.default_rng(5677)
    shuffled = delta.copy()
    for movie in np.unique(groups):
        mask = groups == movie
        shuffled[mask] = rng.permutation(delta[mask])
    y = np.stack([delta, shuffled], axis=1)
    penalty = np.diag(0.5 / w)
    d = cdist(x, x, "sqeuclidean")
    q = cdist(z, x, "sqeuclidean")
    linear = x @ x.T + 1.0
    proj = z @ x.T + 1.0
    output = {
        "persistence": query.persistence.to_numpy(),
        "two": anchor,
        "two_geometry": anchor + proj @ np.linalg.solve(penalty + linear, delta),
    }
    combined, gaussian = [], []
    for width, amplitude in SETTINGS:
        k = amplitude * np.exp(-0.5 * d / width**2)
        v = amplitude * np.exp(-0.5 * q / width**2)
        both = (proj + v) @ np.linalg.solve(penalty + linear + k, y)
        output[f"width_{width}_weight_{amplitude}"] = anchor + both[:, 0]
        combined.append(both)
        gaussian.append((1.0 + v) @ np.linalg.solve(penalty + 1.0 + k, delta))
    corrected, permuted = np.mean(combined, axis=0).T
    output[PRIMARY] = anchor + corrected
    output["shuffled"] = anchor + permuted
    output["gaussian"] = anchor + np.mean(gaussian, axis=0)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", type=Path, default=Path("data/tracks"))
    p.add_argument("--data", type=Path, default=Path("data/perturbations"))
    p.add_argument("--out", type=Path, default=Path("runs/night/curvature"))
    args = p.parse_args()
    data = cohort.read(args.training, args.data)
    folds = cohort.folds(data, estimates)
    cohort.verify(folds, Path("results/night"), PRIMARY)
    scores = cohort.summary(folds)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, df in (("folds", folds), ("summary", scores)):
        df.to_csv(args.out / (name + ".csv"), index=False, float_format="%.8f")
    report = scores.loc[scores.model.eq(PRIMARY)]
    print(report.to_string(index=False))
    print(
        "Passed",
        all(
            report[report.evaluation.eq(split)].mae.item() <= limit
            for split, limit in night_time.LIMITS.items()
        ),
    )


if __name__ == "__main__":
    main()
