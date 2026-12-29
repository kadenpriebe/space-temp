"""Train directly for useful ISL1 family slots and freeze two date transfers."""

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import night_burst as burst
from . import night_horizon as h
from . import night_reverse as r
from . import night_slots as slots
from . import night_swap as swap
from . import night_teague as t
from . import night_visit as v

TARGETS = ("hit", "available", "continuous_value")
LOCK = Path("results/night/yield")


@dataclass
class Families:
    meta: pd.DataFrame
    keys: pd.DataFrame
    membership: np.ndarray
    size: np.ndarray
    fields: np.ndarray
    tie: np.ndarray
    groups: list

    def aggregate(self, features):
        if len(features) != len(self.meta) or not np.isfinite(features).all():
            raise ValueError("Need all live cell inputs")
        means = np.zeros((len(self.keys), features.shape[1]))
        np.add.at(means, self.membership, features)
        means /= np.bincount(self.membership)[:, None]
        return np.column_stack([means, self.size])

    def priorities(self, values):
        if values.shape[0] != len(self.keys) or not np.isfinite(values).all():
            raise ValueError("Incomplete family prediction")
        picks = np.empty_like(values, dtype=int)
        for ix in self.groups:
            tie = np.broadcast_to(self.tie[ix, None], values[ix].shape)
            order = np.lexsort((tie, -values[ix]), axis=0)
            picks[ix] = np.argsort(order, axis=0) + 1
        return picks


def families(meta, date):
    if (
        set(meta.date) != {date}
        or meta.duplicated(["movie", "cell"]).any()
        or meta[slots.KEY].isna().any().any()
    ):
        raise ValueError("Ambiguous live roster")
    grouped = meta.groupby(slots.KEY, sort=True)
    keys = grouped.size().rename("n").reset_index()
    membership = grouped.ngroup().to_numpy()
    n = keys.n.to_numpy()
    if not np.array_equal(np.bincount(membership), n):
        raise ValueError("Inconsistent grouping")
    fields = keys.movie.to_numpy()
    groups = [np.flatnonzero(fields == m) for m in np.unique(fields)]
    size = np.empty(len(keys))
    for ix in groups:
        if len(ix) < 3:
            raise ValueError("Need three families per field")
        size[ix] = rankdata(n[ix]) / (len(ix) + 1)
    return Families(
        meta,
        keys[slots.KEY],
        membership,
        size,
        fields,
        np.random.default_rng(534821).permutation(len(keys)),
        groups,
    )


def targets(units, terminal, strict=False, require_all=False):
    if set(terminal.movie) != set(units.fields):
        raise ValueError("Wrong date for outcomes")
    y = h.attach(units.meta, h.descendants(terminal, 24, strict=strict))
    values = (
        units.meta[slots.KEY]
        .assign(value=y.ISL1)
        .groupby(slots.KEY)
        .value.agg(["mean", "size", "count"])
        .reset_index()
    )
    if not values[slots.KEY].equals(units.keys):
        raise ValueError("Family keys changed")
    if require_all:
        values.loc[values["size"] != values["count"], "mean"] = np.nan
    avg = values["mean"].to_numpy()
    return np.column_stack([avg >= 0.75, np.isfinite(avg), np.nan_to_num(avg)])


def splits(units, date):
    group = units.fields if date == t.TRAIN else units.keys.well.to_numpy()
    if len(np.unique(group)) != (4 if date == t.TRAIN else 2):
        raise ValueError("Missing validation groups")
    for label in np.unique(group):
        left = group != label
        if set(units.fields[left]) & set(units.fields[~left]):
            raise ValueError("Validation field leaked")
        yield left, ~left


def validation(x, labels, units, date):
    truth = labels[:, 0:1]
    out = np.full_like(truth, np.nan)
    for left, right in splits(units, date):
        out[right] = v.shared(x[left], truth[left], units.fields[left], x[right])
    picks = units.priorities(out)
    return {
        "hits": int(truth[picks <= 3].sum()),
        "squared_error": float(np.square(out - truth).sum()),
    }


def select(grid):
    if (
        set(grid.method) != set(r.GRID)
        or grid.method.duplicated().any()
        or not np.isfinite(grid[["hits", "squared_error"]]).all().all()
    ):
        raise ValueError("Incomplete validation grid")
    return (
        grid.sort_values(
            ["hits", "squared_error", "method"], ascending=[False, True, True]
        )
        .iloc[0]
        .method
    )


def digest(units, scores, order):
    def token(x):
        frame = pd.concat([units.keys, pd.DataFrame(x, columns=TARGETS)], axis=1)
        return hashlib.sha256(v.csv(frame).encode()).hexdigest()

    return {
        "families": len(scores),
        "predictions": token(scores),
        "choices": token(order),
    }


def direction(folder, source, target):
    if {source, target} != set(t.FIELDS):
        raise ValueError("Expected opposite dates")
    a, _ = swap.inputs(folder, source)
    b, _ = swap.inputs(folder, target)
    train = families(a.view.meta, source)
    test = families(b.view.meta, target)
    if set(train.fields) & set(test.fields):
        raise ValueError("Repeated field on two dates")
    y = targets(train, h.endpoints(folder, source))
    forecasts, records, checks = {}, [], []

    def features(batch, ticks):
        return batch.current if ticks is None else v.sparse(batch, ticks, True)

    for name, idx in {"current": None, "burst_direct": burst.BURST, **r.GRID}.items():
        x = train.aggregate(features(a, idx))
        if name in r.GRID:
            records.append({"method": name, **validation(x, y, train, source)})
        z = test.aggregate(features(b, idx))
        scores = v.shared(x, y, train.fields, z)
        order = test.priorities(scores)
        forecasts[name] = order
        checks.append({"method": name, **digest(test, scores, order)})
    grid = pd.DataFrame(records)
    chosen = select(grid)
    choice = grid[grid.method == chosen].copy()
    choice["n_tied"] = int((grid.hits == grid.hits.max()).sum())
    choice["train_families"] = len(y)
    choice["train_hits"] = int(y[:, 0].sum())
    choice["train_lost"] = int((y[:, 1] == 0).sum())
    lock = {"selection": choice, "training": grid, "forecasts": pd.DataFrame(checks)}
    return {k: d.assign(train=source, test=target) for k, d in lock.items()}, (
        test,
        forecasts,
        chosen,
    )


def freeze(folder):
    output = []
    models = {}
    for source, target in [(t.TRAIN, t.TEST), (t.TEST, t.TRAIN)]:
        tables, models[target] = direction(folder, source, target)
        output.append(tables)
    return {
        k: pd.concat([part[k] for part in output], ignore_index=True) for k in output[0]
    }, models


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=t.DEFAULT)
    p.add_argument("--out", type=Path, default=Path("runs/night/yield"))
    args = p.parse_args()
    tables, _ = freeze(args.data)
    v.write(tables, args.out)
    print(tables["selection"].to_string(index=False))


if __name__ == "__main__":
    main()
