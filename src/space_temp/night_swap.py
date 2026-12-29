"""Freeze forecasts after substituting another family's earlier SMAD4 at hour 24."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from . import night_horizon as h
from . import night_teague as t
from . import night_visit as v

HOUR = 24
# The earlier times are in two-hour units, from the training-only schedule search.
PLANS = {2: (10,), 3: (7, 10), 4: (7, 8, 10), 5: (1, 7, 8, 10)}
HISTORIES = ("ordered", "selected5")
RANDOM = tuple(f"random_{i:02d}" for i in range(99))
ASSIGNMENTS = ("local", "original", *RANDOM)
SEED = 24199
LOCK = Path("results/night/swap")
TRACKING = [name for name in h.TRACKING if name not in ("x", "y")]
NEIGHBORHOOD = ["near", "spread", "contrast"]
PRIOR = ("tracking", "current", *HISTORIES, "reassigned")


@dataclass(frozen=True)
class Matches:
    donors: np.ndarray  # Rows are recipients, columns follow ASSIGNMENTS.
    closer: np.ndarray
    gaps: dict[str, np.ndarray]


def inputs(folder, date):
    """Read live graphs through hour 24 and scale XY by the visible field diagonal."""
    graphs = t.graphs(folder, date, h.cutoff(HOUR))
    fields, ranks, positions = [], [], []
    offset = 0
    for g in graphs:
        view = h.summarize(g, [h.context(frame) for frame in g.all_cells])
        xy = g.all_cells[-1][:, 2:4]
        diagonal = np.linalg.norm(np.ptp(xy, axis=0))
        if not np.isfinite(diagonal) or diagonal <= 0:
            raise ValueError("No spatial extent")
        positions.append(xy[view.meta.cell.to_numpy() - 1] / diagonal)
        fields.append(view.meta.assign(donor=view.meta.donor + offset))
        ranks.append(view.x)
        offset += len(view.meta)
    all_fields = h.View(
        pd.concat(fields, ignore_index=True), pd.concat(ranks, ignore_index=True)
    )
    return v.panel(graphs, all_fields, HOUR), np.vstack(positions)


def distances(x, xy):
    """Only current-image features and ordinary tracking enter the assignment."""

    def rms(names):
        data = x[names].to_numpy()
        return cdist(data, data) / np.sqrt(len(names))

    return {
        "position": cdist(xy, xy),
        "signal": rms(["now"]),
        "tracking": rms(TRACKING),
        "neighborhood": rms(NEIGHBORHOOD),
    }


def penalty(gaps):
    return sum((0.25 if key == "neighborhood" else 1) * a**2 for key, a in gaps.items())


def check_donors(meta, donors):
    rows = np.arange(len(meta))
    if donors.ndim != 2 or not np.array_equal(
        np.sort(donors, axis=0), np.broadcast_to(rows[:, None], donors.shape)
    ):
        raise ValueError("Each donor must be used exactly once")
    movies = meta.movie.to_numpy()
    roots = meta.root.to_numpy()
    if (movies[donors] != movies[:, None]).any() or (
        roots[donors] == roots[:, None]
    ).any():
        raise ValueError("Donors must share the field and differ in starting family")


def assign(view, xy):
    """Solve field by field, allowing cycles to accommodate odd field sizes."""
    meta = view.meta
    if (
        not meta.index.equals(pd.RangeIndex(len(meta)))
        or not view.x.index.equals(meta.index)
        or meta.duplicated(["movie", "cell"]).any()
        or xy.shape != (len(meta), 2)
    ):
        raise ValueError("Invalid cutoff roster")
    rng = np.random.default_rng(SEED)
    donors = np.full((len(meta), len(ASSIGNMENTS)), -1, int)
    closer = np.zeros(len(meta), bool)
    gaps = {}
    for _, group in meta.groupby("movie"):
        ids, roots = group.index.to_numpy(), group.root.to_numpy()
        local = distances(view.x.loc[ids], xy[ids])
        cost = penalty(local)
        same = roots[:, None] == roots[None, :]

        def solve(matrix, forbidden=same):
            return linear_sum_assignment(np.where(forbidden, np.inf, matrix))[1]

        near = solve(cost)
        order = np.lexsort((group.cell.to_numpy(), cost[np.arange(len(ids)), near]))
        closer[ids[order[: (len(ids) + 1) // 2]]] = True
        donors[ids, 0] = ids[near]
        donors[ids, 1] = group.donor
        for k in range(2, len(ASSIGNMENTS)):
            donors[ids, k] = ids[solve(rng.random(cost.shape))]
        # Convert back to within-field indices when extracting achieved distances.
        used = group.index.get_indexer(donors[ids].ravel()).reshape(len(ids), -1)
        if (used < 0).any():
            raise ValueError("Donor outside the field")
        for key, matrix in local.items():
            if key not in gaps:
                gaps[key] = np.empty(donors.shape)
            gaps[key][ids] = matrix[np.arange(len(ids))[:, None], used]
    check_donors(meta, donors)
    return Matches(donors, closer, gaps)


def balance(meta, matches, masks):
    """Summarize recipient-donor gaps, retaining every random draw and its pool."""
    gaps = matches.gaps
    tight = (
        (gaps["position"] <= 0.25)
        & (gaps["signal"] <= 0.15)
        & (gaps["tracking"] <= 0.35)
    )
    fields = {"all": meta.index, **meta.groupby("movie").groups}
    frames = []
    for cohort, mask in masks.items():
        for movie, index in fields.items():
            ids = index[np.asarray(mask)[index]]
            if not len(ids):
                raise ValueError("No cells for balance check")
            table = {
                "cohort": cohort,
                "movie": movie,
                "method": [*ASSIGNMENTS, "random_pool"],
                "cells": len(ids),
                "tight_share": np.r_[tight[ids].mean(axis=0), tight[ids, 2:].mean()],
            }
            for key, gap in gaps.items():
                a = gap[ids]
                table[key] = np.r_[a.mean(0), a[:, 2:].mean()]
                table[f"{key}_p90"] = np.r_[
                    np.percentile(a, 90, axis=0), np.percentile(a[:, 2:], 90)
                ]
            frames.append(pd.DataFrame(table))
    return pd.concat(frames, ignore_index=True)


def assignments(meta, matches):
    check_donors(meta, matches.donors)
    base = meta[["movie", "cell", "root"]].assign(closer=matches.closer)
    rows = []
    for method, donor in zip(ASSIGNMENTS, matches.donors.T, strict=True):
        pair = base.assign(
            donor_cell=meta.cell.to_numpy()[donor],
            donor_root=meta.root.to_numpy()[donor],
        )
        rows.append(
            {
                "method": method,
                "cells": len(pair),
                "closer": int(matches.closer.sum()),
                "sha256": sha256(v.csv(pair).encode()).hexdigest(),
            }
        )
    return pd.DataFrame(rows)


def swap(query, donors):
    if query.shape != (len(donors), len(h.CURRENT) + 5):
        raise ValueError("Expected current features plus five earlier summaries")
    return np.column_stack([query[:, :-5], query[donors, -5:]])


def forecast(source, target, labels, matches):
    if (
        set(source.view.meta.date) != {t.TRAIN}
        or set(target.view.meta.date) != {t.TEST}
        or not np.array_equal(source.fields[labels.index], labels.fields)
        or v.SETTING != ("mixed", 0.001)
    ):
        raise ValueError("Wrong training date, field or model")
    check_donors(target.view.meta, matches.donors)
    result = {}

    def features(batch, name):
        if name == "selected5":
            return v.sparse(batch, v.ticks(HOUR, PLANS[5]))
        return batch.view.x[h.ARMS[name]].to_numpy()

    for name in ("tracking", "current", *HISTORIES):
        train = features(source, name)[labels.index]
        test = features(target, name)
        variants = {name: test}
        if name in HISTORIES:
            for tag, donor in zip(ASSIGNMENTS, matches.donors.T, strict=True):
                variants[f"{name}_{tag}"] = swap(test, donor)
        # One solve per original model, including all of its substitutions.
        estimates = v.shared(
            train, labels.truth, labels.fields, np.vstack(list(variants.values()))
        )
        result.update(zip(variants, np.split(estimates, len(variants)), strict=True))
    return v.Replay(target.view, result, {}, {}, v.complete(target, PLANS, HOUR))


def verify_prior(fingerprints, path=v.DEFAULT / "predictions.csv"):
    original = pd.read_csv(path)
    baseline = original[
        original.hour.eq(HOUR)
        & original.cohort.eq("original")
        & original.block.eq("main")
        & original.method.isin(PRIOR)
    ]
    current = fingerprints.replace({"method": {"selected5_original": "reassigned"}})
    current = current[current.method.isin(PRIOR)]
    if len(baseline) != len(PRIOR) or not current.set_index(
        "method"
    ).sort_index().equals(baseline.set_index("method").sort_index()):
        raise ValueError("Previous visit forecasts changed")


def freeze(folder):
    """Read the earlier date's labels and the later date's prefix, never its labels."""
    source, _ = inputs(folder, t.TRAIN)
    labels = v.examples({HOUR: source.view}, h.endpoints(folder, t.TRAIN))[HOUR]
    target, xy = inputs(folder, t.TEST)
    matches = assign(target.view, xy)
    run = forecast(source, target, labels, matches)
    records = pd.DataFrame(v.fingerprints(run, HOUR, "original"))
    verify_prior(records)
    tables = {
        "assignments": assignments(target.view.meta, matches),
        "predictions": records,
        "balance": balance(
            target.view.meta,
            matches,
            {"eligible": np.ones(len(xy), bool), "closer": matches.closer},
        ),
    }
    return tables, run, matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=t.DEFAULT)
    parser.add_argument("--out", type=Path, default=Path("runs/night/swap"))
    args = parser.parse_args()
    tables, _, _ = freeze(args.data)
    v.write(tables, args.out)
    gaps = tables["balance"]
    print(
        gaps[
            gaps.movie.eq("all")
            & gaps.method.isin(["local", "original", "random_pool"])
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
