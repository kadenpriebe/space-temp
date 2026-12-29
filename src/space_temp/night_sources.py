"""Compare training sources using one or two recordings from other dates."""

import argparse
import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_curvature as curved
from . import night_reliability as cohort

CONDITIONS = ("ablation", "ablation_palbociclib")
PAIR = "matched_pair"
CONTROLS = ("other_pair", "original_pair", "two")
IDENTITY = ["movie", "condition", "date"]
METRICS = ["model", "source"]


def selections(source, number):
    """Draw dates uniformly without replacement, then one movie per chosen date."""
    groups = [sorted(group.movie.unique()) for _, group in source.groupby("date")]
    if (
        not 1 <= number <= len(groups)
        or source.groupby("movie").date.nunique().max() != 1
    ):
        raise ValueError("Need a unique date per movie and enough dates")
    dates = math.comb(len(groups), number)
    for chosen in itertools.combinations(groups, number):
        probability = 1 / (dates * math.prod(map(len, chosen)))
        for movies in itertools.product(*chosen):
            yield movies, probability


def experiments(source, condition):
    if condition not in CONDITIONS or set(source.condition) != {
        "original",
        *CONDITIONS,
    }:
        raise ValueError("Unexpected input conditions")
    original = source[source.condition == "original"]
    matched = source[source.condition == condition]
    other = source[~source.condition.isin(["original", condition])]
    for name, rows, number in (
        ("matched_single", matched, 1),
        (PAIR, matched, 2),
        ("other_pair", other, 2),
        ("original_pair", original, 2),
    ):
        for movies, probability in selections(rows, number):
            yield name, movies, probability
    for name, rows in (
        ("original_all", original),
        ("matched_all", matched),
        ("additional_all", source[source.condition != "original"]),
        ("pooled", source),
    ):
        yield name, tuple(sorted(rows.movie.unique())), 1.0


def predictions(source, query):
    """This routine has no test outcomes, even for movies sharing the session."""
    if (
        "future" in query
        or query[IDENTITY].drop_duplicates().shape[0] != 1
        or set(source.date) & set(query.date)
        or set(source.movie) & set(query.movie)
        or source.future.isna().any()
        or "WKS220" in set(source.prefix)
    ):
        raise ValueError("Invalid recording split")
    yield "current", (), 1.0, {"simple": query.persistence.to_numpy()}
    yield "two", (), 1.0, {"simple": query.two.to_numpy()}
    for label, movies, weight in experiments(source, query.condition.iloc[0]):
        train = source[source.movie.isin(movies)]
        shift = (train.future - train.two).groupby(train.movie).mean().mean()
        forecasts = curved.estimates(train, query)
        yield (
            label,
            movies,
            weight,
            {"geometry": forecasts["curved"], "intercept": forecasts["two"] + shift},
        )


def evaluate(data):
    films = data[data.prefix != "WKS220"]
    tests = films[films.condition.isin(CONDITIONS)]
    if tests.groupby("date").condition.nunique().max() != 1:
        raise ValueError("Ambiguous date")
    rows = []
    for key, movie in tests.groupby(IDENTITY):
        train = films[films.date.ne(key[2]) & films.future.notna()]
        forecasts = list(predictions(train, movie.drop(columns="future")))
        y = movie.future.to_numpy()
        known = np.isfinite(y)
        if not known.any():
            raise ValueError("No scored tracks in the test movie")
        counts = train.movie.value_counts()
        for label, movies, weight, models in forecasts:
            for name, values in models.items():
                if len(values) != len(y) or not np.isfinite(values).all():
                    raise ValueError("Missing prediction")
                rows.append(
                    {
                        **dict(zip(IDENTITY, key, strict=True)),
                        "forecasts": len(y),
                        "retained": int(known.sum()),
                        "model": name,
                        "source": label,
                        "train_movies": "|".join(movies),
                        "train_n": sum(counts[m] for m in movies),
                        "weight": weight,
                        "mae": np.abs(y[known] - values[known]).mean(),
                    }
                )
    return pd.DataFrame(rows)


def aggregates(fits):
    columns = IDENTITY + ["forecasts", "retained"] + METRICS
    groups = fits.assign(weighted=fits.mae * fits.weight).groupby(
        columns, as_index=False
    )
    movies = groups.agg(
        mae=("weighted", "sum"), fits=("weight", "size"), mass=("weight", "sum")
    )
    if not np.allclose(movies.pop("mass"), 1, rtol=0, atol=1e-12):
        raise ValueError("Incorrect mixture of recording pairs")
    dates = movies.groupby(["date", "condition", *METRICS], as_index=False).mae.mean()
    summary = []
    for scope in ("all", *CONDITIONS):
        for (model, label), group in movies.groupby(METRICS):
            if scope != "all":
                group = group[group.condition == scope]
            by_date = group.groupby("date").mae.mean()
            summary.append(
                {
                    "scope": scope,
                    "model": model,
                    "source": label,
                    "dates": len(by_date),
                    "movies": len(group),
                    "retained": group.retained.sum(),
                    "date_mae": by_date.mean(),
                    "track_mae": np.average(group.mae, weights=group.retained),
                }
            )
    return movies, dates, pd.DataFrame(summary)


def decisions(dates):
    chosen = dates[dates.model.isin(["simple", "geometry"])]
    scores = chosen.pivot(index=["date", "condition"], columns="source", values="mae")
    if scores.isna().any().any() or len(scores) != 7:
        raise ValueError("Missing date scores")
    vs = scores[list(CONTROLS)]
    wins = vs.gt(scores[PAIR], axis=0)
    conditions = scores.groupby("condition").mean()
    if set(conditions.index) != set(CONDITIONS):
        raise ValueError("Missing condition")
    margin = (scores[PAIR].mean() <= 0.95 * vs.mean()).all()
    both = conditions[list(CONTROLS)].gt(conditions[PAIR], axis=0).all().all()
    joint = int(wins.all(axis=1).sum())
    return pd.DataFrame(
        [
            {
                "margin": margin,
                "both_conditions": both,
                "joint_dates": joint,
                "passed": margin and both and joint >= 4,
                "second_movie_helped": scores[PAIR].mean()
                < scores.matched_single.mean(),
                "second_movie_wins": int((scores[PAIR] < scores.matched_single).sum()),
            }
        ]
    )


def verify(movies, reference):
    old = pd.read_csv(reference / "curvature/folds.csv")
    for method, label in [
        ("curved", "original_all"),
        ("persistence", "current"),
        ("two", "two"),
    ]:
        prev = old[old.condition.isin(CONDITIONS) & old.model.eq(method)]
        new = movies[
            movies.model.isin(["geometry", "simple"]) & movies.source.eq(label)
        ]
        keys = [*IDENTITY, "forecasts", "retained"]
        left = prev.set_index(keys, verify_integrity=True).mae.sort_index()
        right = new.set_index(keys, verify_integrity=True).mae.sort_index()
        if (
            len(left) != 10
            or not left.index.equals(right.index)
            or not np.allclose(left, right, atol=5.1e-9, rtol=0)
        ):
            raise ValueError("Original scores or populations changed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", type=Path, default=Path("data/tracks"))
    p.add_argument("--data", type=Path, default=Path("data/perturbations"))
    p.add_argument("--out", type=Path, default=Path("runs/night/sources"))
    args = p.parse_args()
    fits = evaluate(cohort.read(args.training, args.data))
    movies, dates, summary = aggregates(fits)
    verify(movies, Path("results/night"))
    decision = decisions(dates)
    tables = {
        "fits": fits,
        "movies": movies,
        "dates": dates,
        "summary": summary,
        "decision": decision,
    }
    args.out.mkdir(exist_ok=True, parents=True)
    for name, table in tables.items():
        table.to_csv(args.out / (name + ".csv"), index=False, float_format="%.8f")
    print(decision.to_string(index=False))


if __name__ == "__main__":
    main()
