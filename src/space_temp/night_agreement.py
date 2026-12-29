"""Post hoc comparison of ranking and three-slot decisions on frozen schedules."""

import argparse
import itertools
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_horizon as h
from . import night_lineage as model
from . import night_reverse as rev
from . import night_reverse_score as reverse
from . import night_slots as slots
from . import night_teague as t
from . import night_visit as v

REFERENCE = Path("results/night/reverse-score")
RANKINGS = ("markers", "isl1", "family", "zero", "binary")
CONTROLS = (*rev.BASE, rev.EVEN)


def correlations(y, forecasts):
    """Field-level Spearman for one endpoint or an equal-weight panel of markers."""
    if y.ndim == 1:
        y, forecasts = y[:, None], forecasts[:, :, None]
    if (
        forecasts.ndim != 3
        or forecasts.shape[::2] != y.shape
        or not np.isfinite(y).all()
        or not np.isfinite(forecasts).all()
    ):
        raise ValueError("Mismatched or nonfinite field inputs")
    if len(y) < 5 or (np.ptp(y, axis=0) == 0).any():
        return np.full(forecasts.shape[1], np.nan)
    return model.correlations(y, forecasts).mean(axis=1)


def forecast_means(meta, forecasts, families):
    """Average all eligible cells even if only some have registered descendants."""
    values = pd.DataFrame(
        {name: p[:, t.MARKERS.index("ISL1")] for name, p in forecasts.items()}
    )
    if len(values) != len(meta) or not meta.index.equals(values.index):
        raise ValueError("Incorrect cell order")
    means = values.groupby([meta[k] for k in slots.KEY]).mean()
    fixed = families.set_index(slots.KEY)
    if not fixed.index.is_unique or not means.index.equals(fixed.index):
        raise ValueError("Changed family roster")
    order = fixed[["pick_" + k for k in forecasts]].to_numpy()
    estimates = means.to_numpy()
    if not np.isfinite(estimates).all():
        raise ValueError("Missing family prediction")
    for ids in families.groupby("movie").indices.values():
        expected = np.arange(1, len(ids) + 1)[:, None]
        if (np.sort(order[ids], axis=0) != expected).any():
            raise ValueError("Invalid family ordering")
        # Keep the frozen cutoff tie break only for allocating the slots.
        sorted_values = np.take_along_axis(
            estimates[ids], order[ids].argsort(axis=0), axis=0
        )
        if (np.diff(sorted_values, axis=0) > 0).any():
            raise ValueError("Family predictions disagree with locked order")
    return estimates, order <= 3


def family_targets(meta, cells, families, reference_sizes):
    """Keep exact ties through both averages before ranking the family values.

    Terminal stain ranks are integers or half-integers. A cell with k registered
    descendants in a field of N has a mean normalized rank in steps of 1/(2kN).
    """
    if not meta[["movie", "cell"]].equals(cells[["movie", "cell"]]):
        raise ValueError("Misaligned endpoint rows")
    keys = list(meta[slots.KEY].itertuples(index=False, name=None))
    contributors = defaultdict(list)
    for key, count, value in zip(keys, cells.matches, cells.ISL1, strict=True):
        if count:
            denominator = 2 * int(count) * int(reference_sizes[key[0]])
            numerator = value * denominator
            if not np.isfinite(numerator) or abs(numerator - round(numerator)) > 1e-8:
                raise ValueError("Unexpected stain rank")
            contributors[key].append(Fraction(round(numerator), denominator))
    result = []
    for key in families[slots.KEY].itertuples(index=False, name=None):
        values = contributors[key]
        result.append(float(sum(values) / len(values)) if values else np.nan)
    return np.array(result)


def family_scores(y, estimates, selected):
    """No label is a lost slot. Zero coding is a utility diagnostic, not a stain."""
    if (
        selected.shape != estimates.shape
        or len(y) != len(estimates)
        or selected.dtype != bool
        or not (selected.sum(axis=0) == 3).all()
    ):
        raise ValueError("Need three fixed slots per method and field")
    observed = np.isfinite(y)
    if np.isinf(y).any() or not ((0 < y[observed]) & (y[observed] <= 1)).all():
        raise ValueError("Expected positive percentile ranks or missing values")
    hits = y >= 0.75
    return {
        "family": correlations(y[observed], estimates[observed]),
        "zero": correlations(np.where(observed, y, 0.0), estimates),
        "binary": correlations(hits.astype(float), estimates),
        "hits": selected[hits].sum(axis=0),
        "lost": selected[~observed].sum(axis=0),
    }


def field_scores(date, run, families, terminal):
    names = list(run.forecasts)
    if (
        set(names) != set(rev.GRID) | set(rev.BASE)
        or set(run.view.meta.date) != {date}
        or set(run.view.meta.movie) != set(terminal.movie)
    ):
        raise ValueError("Incorrect forecast schedules or date")
    meta = run.view.meta
    estimates, selected = forecast_means(meta, run.forecasts, families)
    pred = np.stack(list(run.forecasts.values()), axis=1)
    block = t.MARKERS.index("ISL1")
    result, coverage = [], []
    sizes = terminal.groupby("movie").registered.sum()
    for mode in reverse.MODES:
        strict = mode == "consecutive"
        cells = h.attach(meta, h.descendants(terminal, 24, strict))
        outcomes = family_targets(meta, cells, families, sizes)
        for movie, group in meta.groupby("movie"):
            idx = group.index
            keep = idx[cells.matches.loc[idx] > 0]
            truth = cells.loc[keep, list(t.MARKERS)].to_numpy()
            ids = np.flatnonzero(families.movie == movie)
            y = outcomes[ids]
            keys = {"test": date, "mode": mode, "movie": movie}
            result.append(
                pd.DataFrame(
                    {
                        **keys,
                        "method": names,
                        "units": len(keep),
                        "markers": correlations(truth, pred[keep]),
                        "isl1": correlations(truth[:, block], pred[keep, :, block]),
                        **family_scores(y, estimates[ids], selected[ids]),
                    }
                )
            )
            coverage.append(
                {
                    **keys,
                    "cells": len(idx),
                    "observed_cells": len(keep),
                    "families": len(y),
                    "observed_families": int(np.isfinite(y).sum()),
                    "available_hits": int((y >= 0.75).sum()),
                }
            )
    return pd.concat(result, ignore_index=True), pd.DataFrame(coverage)


def comparisons(fields, n_fields):
    """Use exactly the two existing controls and the original direction thresholds."""
    pieces = []
    for role in RANKINGS:
        table = reverse.compare(
            fields.assign(rank_score=fields[role]), n_fields
        ).set_index("method")
        if not pieces:
            pieces.append(
                table[
                    ["hits", "lost", "min_hit_gain", "worst_field_gain", "choice_pass"]
                ]
            )
        block = table[
            ["rank_score", "min_rank_gain", "fewest_field_wins", "rank_pass"]
        ].copy()
        if not np.isfinite(block.rank_score).all():
            # A field with too few units or a constant target invalidates the
            # entire comparison. Never drop it, or count it as a failed test.
            block["rank_pass"] = pd.NA
            block["fewest_field_wins"] = np.nan
        block.columns = [role, role + "_gain", role + "_wins", role + "_pass"]
        pieces.append(block)
    return pd.concat(pieces, axis=1).reset_index()


def verify(fields, grid, folder=REFERENCE):
    """Require the old populations, all three-marker scores and every choice outcome."""

    def match(current, saved, keys):
        a = current.set_index(keys).sort_index()
        b = saved.set_index(keys).sort_index()
        if (
            not a.index.is_unique
            or not a.index.equals(b.index)
            or not np.allclose(
                a[b.columns].to_numpy(dtype=float),
                b.to_numpy(dtype=float),
                atol=5.1e-9,
                rtol=0,
            )
        ):
            raise ValueError("Earlier reverse results changed")

    for date in t.FIELDS:
        previous = pd.read_csv(folder / f"fields_{date}.csv", dtype={"test": str})
        mask = fields.test == date
        match(
            fields[mask].rename(columns={"markers": "rank_score"}),
            previous,
            ["test", "mode", "movie", "method"],
        )
    match(
        grid.rename(
            columns={
                "markers": "rank_score",
                "markers_gain": "min_rank_gain",
                "markers_wins": "fewest_field_wins",
                "markers_pass": "rank_pass",
            }
        ),
        pd.read_csv(folder / "grid.csv", dtype={"test": str}),
        ["test", "mode", "method"],
    )


def counts(grid, schedules):
    """Pair schedules across dates before counting intersections with allocation."""
    totals, overlap = [], []
    for mode, data in grid.groupby("mode"):
        subset = data[data.method.isin(schedules)]
        if (
            set(subset.method) != set(schedules)
            or set(subset.test) != set(t.FIELDS)
            or subset.duplicated(["method", "test"]).any()
            or len(subset) != len(schedules) * len(t.FIELDS)
        ):
            raise ValueError("Missing schedule or transfer direction")
        for scope in (*t.FIELDS, "both"):
            part = subset if scope == "both" else subset[subset.test == scope]
            by = part.groupby("method")
            gain = by.min_hit_gain.min()
            allocation = by.choice_pass.all()
            key = {"mode": mode, "test": scope, "schedules": len(gain)}
            passed = {"choice": allocation}
            for role in RANKINGS:
                col = role + "_pass"
                label = {**key, "ranking": role, "choice": int(allocation.sum())}
                if part[col].isna().any():
                    totals.append({**label, "status": "inconclusive"})
                    continue
                current = by[col].all()
                passed[role] = current
                totals.append(
                    {
                        **label,
                        "status": "scored",
                        "rank": int(current.sum()),
                        "joint": int((current & allocation).sum()),
                        "loss_somewhere": int((current & gain.lt(0)).sum()),
                        "tie_minimum": int((current & gain.eq(0)).sum()),
                        "one_short": int((current & gain.eq(1)).sum()),
                        "lost_field": int((current & gain.ge(2) & ~allocation).sum()),
                    }
                )
            for a, b in itertools.combinations((*RANKINGS, "choice"), 2):
                pair = {**key, "left": a, "right": b}
                if a not in passed or b not in passed:
                    overlap.append({**pair, "status": "inconclusive"})
                    continue
                x, y = passed[a], passed[b]
                overlap.append(
                    {
                        **pair,
                        "status": "scored",
                        "left_only": int((x & ~y).sum()),
                        "right_only": int((~x & y).sum()),
                        "both": int((x & y).sum()),
                        "neither": int((~x & ~y).sum()),
                    }
                )
    return pd.DataFrame(totals).convert_dtypes(), pd.DataFrame(overlap).convert_dtypes()


def tolerance_check(fields, grid):
    """Count a field as a win only above 1e-12, leaving the mean gain rule alone."""
    adjusted = grid.copy()
    for (date, mode), block in fields.groupby(["test", "mode"]):
        idx = adjusted.index[(adjusted.test == date) & (adjusted["mode"] == mode)]
        for role in RANKINGS:
            if adjusted.loc[idx, role + "_pass"].isna().any():
                continue
            scores = block.pivot(index="method", columns="movie", values=role)
            for control in rev.BASE:
                wins = (scores - scores.loc[control]).gt(1e-12).sum(axis=1)
                majority = adjusted.loc[idx, "method"].map(wins) > scores.shape[1] / 2
                adjusted.loc[idx, role + "_pass"] &= majority
    return adjusted


def summarize(fields, coverage):
    grid = pd.concat(
        [
            comparisons(group, t.FIELDS[date]).assign(test=date, mode=mode)
            for (date, mode), group in fields.groupby(["test", "mode"])
        ],
        ignore_index=True,
    )
    for key in RANKINGS:
        grid[key + "_wins"] = grid[key + "_wins"].astype("Int64")
        grid[key + "_pass"] = grid[key + "_pass"].astype("boolean")
    verify(fields, grid)
    totals, overlap = counts(grid, rev.GRID)
    alternate, _ = counts(tolerance_check(fields, grid), rev.GRID)
    totals = totals.merge(
        alternate[["mode", "test", "ranking", "rank", "joint"]],
        on=["mode", "test", "ranking"],
        suffixes=("", "_with_tolerance"),
        validate="one_to_one",
    )
    return {
        "coverage": coverage,
        **{"fields_" + date: fields[fields.test == date] for date in t.FIELDS},
        "grid": grid,
        "primary": grid[grid.method.isin(CONTROLS)],
        "counts": totals,
        "overlap": overlap,
    }


def run(folder):
    locked = reverse.checked(folder)
    fields, coverage = [], []
    for date in t.FIELDS:
        scores, roster = field_scores(date, *locked[date], h.endpoints(folder, date))
        fields.append(scores)
        coverage.append(roster)
    return summarize(
        pd.concat(fields, ignore_index=True), pd.concat(coverage, ignore_index=True)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=t.DEFAULT)
    parser.add_argument("--out", type=Path, default=Path("runs/night/agreement"))
    args = parser.parse_args()
    tables = run(args.data)
    v.write(tables, args.out)
    print(tables["counts"].to_string(index=False))


if __name__ == "__main__":
    main()
