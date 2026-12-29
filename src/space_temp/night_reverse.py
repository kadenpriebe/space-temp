"""Freeze every five-visit direct prediction in both date transfer directions."""

import argparse
from pathlib import Path

import pandas as pd

from . import night_burst as burst
from . import night_horizon as h
from . import night_slots as s
from . import night_swap as swap
from . import night_teague as t
from . import night_visit as v

BASE = ("current", "burst_direct")
LOCK = Path("results/night/reverse")


def schedule(steps):
    return "_".join(f"{2 * x:02d}" for x in steps)


EVEN = schedule(v.even(5))
GRID = {schedule(step): v.ticks(24, step) for step in v.candidates(5)}


def training(meta, terminal, source, target):
    if (
        {source, target} != set(t.FIELDS)
        or set(meta.date) != {source}
        or set(meta.movie) != set(terminal.movie)
        or meta.movie.nunique() != t.FIELDS[source]
        or not meta.movie.str.startswith(source + "_").all()
    ):
        raise ValueError("Training requires the opposite date alone")
    joined = h.attach(meta, h.descendants(terminal, 24))
    scored = joined[joined.matches > 0]
    y = scored.groupby("movie")[list(t.MARKERS)].rank(pct=True)
    if scored.movie.nunique() != t.FIELDS[source] or y.isna().any().any():
        raise ValueError("Missing training fields or stain values")
    return v.Examples(scored.index.to_numpy(), y.to_numpy(), scored.movie.to_numpy())


def order(meta, outcomes, date):
    """Store only the integer family rankings, in small batches for memory use."""
    ranking = []
    choices = []
    names = list(outcomes)
    for start in range(0, len(names), 24):
        batch = names[start : start + 24]
        families, digests = s.priorities(meta, outcomes, rules=batch, expected=date)
        part = families.set_index(s.KEY)[["pick_" + name for name in batch]]
        if ranking and not part.index.equals(ranking[0].index):
            raise ValueError("Family keys changed between blocks")
        ranking.append(part)
        choices.append(digests)
    return pd.concat(ranking, axis=1).reset_index(), pd.concat(
        choices, ignore_index=True
    )


def check_prior(predictions, choices):
    """Confirm all three earlier forecasts and their six family lists."""
    mapping = {schedule(swap.PLANS[5]): "direct5"}
    for label, df, keys in [
        ("predictions", predictions, ["method"]),
        ("choices", choices, ["method", "movie"]),
    ]:
        earlier = pd.read_csv(burst.LOCK / (label + ".csv"))
        keep = (
            earlier[earlier.method.isin([*BASE, "direct5"])]
            .set_index(keys)
            .sort_index()
        )
        subset = df[df.method.isin([*BASE, *mapping])]
        now = (
            subset.assign(method=subset.method.replace(mapping))
            .set_index(keys)
            .sort_index()
        )
        if len(keep) != (3 if label == "predictions" else 18) or not now.equals(keep):
            raise ValueError("Forecasts or family choices changed")


def direction(folder, source, target):
    left, _ = swap.inputs(folder, source)
    right, _ = swap.inputs(folder, target)
    if set(right.view.meta.date) != {target} or set(left.fields) & set(right.fields):
        raise ValueError("Incorrect prediction date")
    labels = training(left.view.meta, h.endpoints(folder, source), source, target)

    def fit(x, y):
        return v.shared(x[labels.index], labels.truth, labels.fields, y)

    outcomes = {"current": fit(left.current, right.current)}
    for name, ticks in {"burst_direct": burst.BURST, **GRID}.items():
        outcomes[name] = fit(v.sparse(left, ticks, True), v.sparse(right, ticks, True))
    replay = v.Replay(right.view, outcomes, {}, {}, v.complete(right, swap.PLANS, 24))
    pred = pd.DataFrame(v.fingerprints(replay, 24, "original"))
    family, choices = order(right.view.meta, outcomes, target)
    if target == t.TEST:
        check_prior(pred, choices)
    return (
        {
            "predictions": pred.assign(
                train=source, test=target, train_cells=len(labels.index)
            ),
            "choices": choices.assign(test=target),
        },
        replay,
        family,
    )


def freeze(folder):
    tables = []
    models = {}
    for train, test in [(t.TRAIN, t.TEST), (t.TEST, t.TRAIN)]:
        lock, replay, family = direction(folder, train, test)
        tables.append(lock)
        models[test] = (replay, family)
    return {
        k: pd.concat([d[k] for d in tables], ignore_index=True) for k in tables[0]
    }, models


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=t.DEFAULT)
    p.add_argument("--out", type=Path, default=Path("runs/night/reverse"))
    args = p.parse_args()
    tables, _ = freeze(args.data)
    v.write(tables, args.out)
    print(
        tables["predictions"]
        .groupby("test")
        .agg({"method": "size", "forecasts": "max", "train_cells": "max"})
    )


if __name__ == "__main__":
    main()
