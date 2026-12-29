"""Learn within-movie contrasts and test whether they predict cell differences."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist

from . import night_curvature as curve
from . import night_relative, night_time
from . import night_reliability as cohort

PRIMARY = "contrast"


def within(groups):
    """Center each training movie separately, without pooling their offsets."""
    same = groups[:, None] == groups[None, :]
    return np.eye(len(groups)) - same / same.sum(axis=1, keepdims=True)


def estimate(train, query):
    original = curve.estimates(train, query)
    if query.movie.nunique() != 1:
        raise ValueError("Expected one cutoff roster")
    groups = train.movie.to_numpy()
    labels, index, counts = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1 / (len(labels) * counts[index])
    penalty = np.diag(0.5 / w)
    h = within(groups)
    x = train[cohort.GEOMETRY].to_numpy()
    z = query[cohort.GEOMETRY].to_numpy()
    center = w @ x
    scale = np.sqrt(w @ (x - center) ** 2)
    scale[scale < 1e-10] = 1
    x, z = (x - center) / scale, (z - center) / scale
    target = (train.future - train.two).to_numpy()
    shuffled = target.copy()
    rng = np.random.default_rng(5677)
    for m in labels:
        shuffled[groups == m] = rng.permutation(target[groups == m])
    y = h @ np.stack([target, shuffled], axis=1)
    d = cdist(x, x, "sqeuclidean")
    a = cdist(z, x, "sqeuclidean")
    estimates = []
    for width, amplitude in curve.SETTINGS:
        k = x @ x.T + 1 + amplitude * np.exp(-0.5 * d / width**2)
        q = z @ x.T + 1 + amplitude * np.exp(-0.5 * a / width**2)
        fit = np.linalg.solve(h @ k @ h + penalty, y)
        estimates.append((q - q.mean(axis=0)) @ h @ fit)
    correction, noise = np.mean(estimates, axis=0).T
    anchor = original["two"]
    shift = (original[curve.PRIMARY] - anchor).mean()
    return {
        **{
            m: original[m]
            for m in ["persistence", "two", "two_geometry", curve.PRIMARY]
        },
        PRIMARY: anchor + correction,
        "shuffled": anchor + noise,
        "center_test": original[curve.PRIMARY] - shift,
        "mean_only": anchor + shift,
    }


def difference_error(predicted, observed):
    errors = np.asarray(predicted) - np.asarray(observed)
    valid = errors[np.isfinite(observed)]
    if not np.isfinite(valid).all():
        raise ValueError("Missing prediction")
    if len(valid) < 2:
        return np.nan
    # |(p_i - p_j) - (y_i - y_j)| is the distance between two residuals.
    return pdist(valid[:, None], "cityblock").mean()


def evaluate(frame):
    saved = {}

    def record(train, query):
        results = estimate(train, query)
        key = (query.movie.iat[0], tuple(sorted(train.movie.unique())))
        saved[key] = results
        return results

    folds = cohort.folds(frame, record)
    night_relative.check(folds, Path("results/night"), PRIMARY)
    source = frame.loc[(frame.condition == "original") & frame.future.notna()]
    distances = []
    for row in folds.itertuples():
        target = frame[frame.movie == row.movie]
        fit = (
            source
            if row.split == "transfer"
            else source[~source[row.split].isin(target[row.split])]
        )
        predictions = saved[row.movie, tuple(sorted(fit.movie.unique()))][row.model]
        distances.append(difference_error(predictions, target.future.to_numpy()))
    folds["difference"] = distances
    folds["pairs"] = folds.retained * (folds.retained - 1) // 2
    usable = folds[folds.pairs > 0]
    pairs = cohort.summary(
        usable.drop(columns="mae").rename(columns={"difference": "mae"})
    )
    # Per-track weighting is not part of the pair estimand.
    pairs = pairs[pairs.weight != "retained"].rename(columns={"mae": "difference"})
    levels = cohort.summary(folds)
    return folds, levels, pairs


def decisions(levels, pairs):
    result = {}
    for fold, limit in night_time.LIMITS.items():
        row = levels.loc[levels.evaluation.eq(fold) & levels.model.eq(PRIMARY)]
        result[fold] = row.mae.item() <= limit
    for split, weight in [("movie", "movie"), ("ablation_all", "prefix")]:
        row = (
            pairs[pairs.evaluation.eq(split) & pairs.weight.eq(weight)]
            .set_index("model")
            .difference
        )
        result["pairs_" + split] = bool(
            row[PRIMARY] <= 0.95 * min(row["two"], row[curve.PRIMARY])
            and row[PRIMARY] < row["shuffled"]
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", type=Path, default=Path("data/tracks"))
    p.add_argument("--data", type=Path, default=Path("data/perturbations"))
    p.add_argument("--out", type=Path, default=Path("runs/night/contrast"))
    args = p.parse_args()
    folds, levels, pairs = evaluate(cohort.read(args.training, args.data))
    flags = decisions(levels, pairs)
    args.out.mkdir(parents=True, exist_ok=True)
    for key, frame in [
        ("folds", folds),
        ("summary", levels),
        ("pairs", pairs),
        ("decision", pd.DataFrame([flags])),
    ]:
        frame.to_csv(args.out / (key + ".csv"), index=False, float_format="%.8f")
    print(flags)


if __name__ == "__main__":
    main()
