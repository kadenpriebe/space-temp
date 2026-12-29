"""Challenge the locked two-reading forecast with movie-wide shifts and contrasts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import night_freeze, night_holdout

METRICS = [
    "persistence",
    "two",
    "shift_only",
    "scale_only",
    "centered",
    "contrast_current",
    "contrast_two",
    "inversion_current",
    "inversion_two",
]


def controls(current, two):
    """Estimate shared offsets using all forecastable cells, including later losses."""
    if not np.isfinite([current, two]).all() or np.any(current <= 0):
        raise ValueError("The relative correction requires positive current readings")
    delta = two - current
    offset = np.median(delta)
    factor = np.median(two / current)
    return {
        "persistence": current,
        "two": two,
        "shift_only": current + offset,
        "scale_only": current * factor,
        "centered": two - offset,
    }


def contrasts(prediction, target):
    """Absolute error in pairwise differences and the fraction ordered incorrectly."""
    i, j = np.triu_indices(len(target), 1)
    p = prediction[i] - prediction[j]
    y = target[i] - target[j]
    if not np.any(y):
        raise ValueError("Need at least two distinct targets")
    order = np.sign(p) * np.sign(y)
    # A prediction tie costs half a reversal. A target tie has no preferred order.
    return np.abs(p - y).mean(), (1 - order[y != 0].mean()) / 2


def movie_scores(g):
    estimates = controls(g.persistence.to_numpy(), g.two.to_numpy())
    keep = g.status.eq("ok").to_numpy()
    y = g.future.to_numpy()[keep]
    if not np.isfinite(y).all():
        raise ValueError("Missing scored outcome")
    errors = {key: np.abs(pred[keep] - y).mean() for key, pred in estimates.items()}
    for key, tag in [("persistence", "current"), ("two", "two")]:
        errors["contrast_" + tag], errors["inversion_" + tag] = contrasts(
            estimates[key][keep], y
        )
    return {
        "forecasts": len(g),
        "retained": len(y),
        "retention": len(y) / len(g),
        "pairs": len(y) * (len(y) - 1) // 2,
        "offset": np.median(g.two - g.persistence),
        "factor": np.median(g.two / g.persistence),
        "gain": errors["persistence"] - errors["two"],
        **errors,
    }


def aggregate(movies, group, weight, omitted="none"):
    """Only the weight of each movie changes. The scored tracks are fixed."""
    keys = {"prefix": "acquisition", "date": "session", "movie": "movie"}
    if weight in keys:
        w = 1 / movies.groupby(keys[weight]).movie.transform("size")
    elif weight in {"forecasts", "retained"}:
        w = movies[weight]
    else:
        raise ValueError("Unknown movie weighting rule")
    scores = dict(
        zip(METRICS, np.average(movies[METRICS], weights=w, axis=0), strict=True)
    )

    def reduction(ref, test):
        return 100 * (1 - scores[test] / scores[ref]) if scores[ref] > 0 else np.nan

    return {
        "group": group,
        "weight": weight,
        "omitted_prefix": omitted,
        "movies": len(movies),
        "forecasts": movies.forecasts.sum(),
        "retained": movies.retained.sum(),
        **scores,
        "reduction_pct": reduction("persistence", "two"),
        "centered_reduction_pct": reduction("persistence", "centered"),
        "contrast_reduction_pct": reduction("contrast_current", "contrast_two"),
    }


def associations(movies):
    """Describe associations with gain, giving every movie equal weight."""
    for key in ("forecasts", "retained", "retention"):

        def rho(df, column=key):
            return spearmanr(df[column], df.gain).statistic

        omitted = [rho(movies.drop(index=i)) for i in movies.index]
        yield {
            "variable": key,
            "rho": rho(movies),
            "omit_one_movie_min": min(omitted),
            "omit_one_movie_max": max(omitted),
        }


def tables(frame, published):
    target = frame[frame.condition.isin(night_holdout.PRIMARY)]
    columns = ["movie", "acquisition", "condition"]
    rows = [
        {**dict(zip(columns, keys, strict=True)), **movie_scores(g)}
        for keys, g in target.groupby(columns)
    ]
    movies = pd.DataFrame(rows).sort_values("movie").reset_index(drop=True)
    ref = published[published.condition.isin(night_holdout.PRIMARY)].sort_values(
        "movie"
    )
    if (
        not movies[columns].equals(ref[columns].reset_index(drop=True))
        or not np.array_equal(
            movies[["forecasts", "retained"]], ref[["forecasts", "ok"]]
        )
        or not np.allclose(
            movies[["persistence", "two"]],
            ref[["persistence", "two"]],
            rtol=0,
            atol=5.1e-9,
        )
    ):
        raise ValueError("Could not reproduce the original movie scores")
    movies["session"] = ref.session.to_numpy()
    summary = []
    for group, subset in [("all", movies), *movies.groupby("condition")]:
        for weight in ("prefix", "date", "movie", "forecasts", "retained"):
            summary.append(aggregate(subset, group, weight))
    for code in sorted(movies.acquisition.unique()):
        subset = movies[movies.acquisition != code]
        summary.append(aggregate(subset, "all", "prefix", code))
    return {
        "movies": movies,
        "summary": pd.DataFrame(summary),
        "associations": pd.DataFrame(associations(movies)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, default=Path("data/tracks"))
    parser.add_argument("--data", type=Path, default=Path("data/perturbations"))
    parser.add_argument("--results", type=Path, default=Path("results/night"))
    parser.add_argument("--out", type=Path, default=Path("runs/night/drift"))
    args = parser.parse_args()
    forecasts = night_freeze.forecasts(args.training, args.data)
    scored = night_holdout.open_after_check(
        forecasts, args.data, args.results / "frozen/predictions.csv"
    )
    results = tables(scored, pd.read_csv(args.results / "holdout/movies.csv"))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, df in results.items():
        df.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    print(results["summary"].head(5).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
