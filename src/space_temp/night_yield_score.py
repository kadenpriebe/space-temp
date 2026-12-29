"""Evaluate the frozen family decision rule against models trained on cells."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_horizon as h
from . import night_reverse as r
from . import night_reverse_score as old
from . import night_teague as t
from . import night_visit as v
from . import night_yield as y

MODES = {
    "current_cells": (False, False),
    "consecutive": (True, False),
    "all_members": (False, True),
}
RULES = [*y.TARGETS, "cell"]


def field_counts(picks, truth, groups):
    if picks.shape != (len(truth), len(RULES), len(r.GRID) + 2):
        raise ValueError("Incomplete method matrix")
    counts = []
    for ix in groups:
        keep = picks[ix] <= 3
        if not (keep.sum(axis=0) == 3).all():
            raise ValueError("Every method must choose three distinct families")
        hits = (keep * truth[ix, 0, None, None]).sum(axis=0).astype(int)
        lost = (keep * (1 - truth[ix, 1, None, None])).sum(axis=0).astype(int)
        counts.append((hits, lost))
    return np.array(counts)


def compare(delta):
    """Require at least two extra hits and no loss in any individual field."""
    return (delta.sum(axis=0) >= 2) & (delta.min(axis=0) >= 0)


def outcomes(date, mode, names, selected, counts, fields):
    hits, lost = counts[:, 0], counts[:, 1]
    if (
        len(hits) != t.FIELDS[date]
        or names[:2] != list(r.BASE)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Controls or fields changed")
    gains = [hits[:, 0, :] - hits[:, 0, i : i + 1] for i in (0, 1)]
    change = hits[:, 0, :] - hits[:, 3, :]
    timing = compare(gains[0]) & compare(gains[1])
    learning = compare(change)
    grid = pd.DataFrame(
        {
            "test": date,
            "mode": mode,
            "schedule": names,
            "selected": np.array(names) == selected,
        }
    )
    for k, rule in enumerate(RULES):
        grid[rule + "_hits"] = hits[:, k].sum(axis=0)
        grid[rule + "_lost"] = lost[:, k].sum(axis=0)
    for label, diff in zip(("current", "burst", "cell"), [*gains, change], strict=True):
        grid["gain_" + label] = diff.sum(axis=0)
        grid["min_" + label] = diff.min(axis=0)
    grid["timing"] = timing
    grid["learning"] = learning
    pieces = []
    for k, movie in enumerate(fields):
        block = pd.DataFrame(
            {"test": date, "mode": mode, "schedule": names, "movie": movie}
        )
        for j, rule in enumerate(RULES):
            block[rule + "_hits"] = hits[k, j]
            block[rule + "_lost"] = lost[k, j]
        pieces.append(block)
    return grid, pd.concat(pieces, ignore_index=True)


def date_scores(folder, date, new_run, old_run):
    units, forecast, selected = new_run
    replay, family = old_run
    if not units.meta.equals(replay.view.meta) or not units.keys.equals(
        family[units.keys.columns]
    ):
        raise ValueError("Different test families or cells")
    names = list(forecast)
    columns = ["pick_" + k for k in names]
    cell = family[columns].to_numpy()
    picks = np.concatenate(
        [np.stack(list(forecast.values()), axis=2), cell[:, None, :]], axis=1
    )
    fields = [units.fields[ix[0]] for ix in units.groups]
    terminal = h.endpoints(folder, date)
    scores = []
    rows = []
    for mode, (strict, all_members) in MODES.items():
        truth = y.targets(units, terminal, strict, all_members)
        counts = field_counts(picks, truth, units.groups)
        grid, detail = outcomes(date, mode, names, selected, counts, fields)
        scores.append(grid)
        rows.append(detail)
    combined = pd.concat(rows, ignore_index=True)
    published = pd.read_csv(
        Path("results/night/reverse-score") / ("fields_" + date + ".csv")
    ).rename(columns={"method": "schedule", "hits": "cell_hits", "lost": "cell_lost"})

    def indexed(frame):
        return frame.set_index(["mode", "movie", "schedule"])[
            ["cell_hits", "cell_lost"]
        ].sort_index()

    if not indexed(published).equals(
        indexed(combined[combined["mode"] != "all_members"])
    ):
        raise ValueError("Prior decision counts changed")
    return pd.concat(scores, ignore_index=True), combined


def counts(grid):
    rows = []
    for mode in MODES:
        data = grid[(grid["mode"] == mode) & grid.schedule.isin(r.GRID)]
        for date in [*t.FIELDS, "both"]:
            subset = data if date == "both" else data[data.test == date]
            checks = subset.groupby("schedule")[["timing", "learning"]].all()
            if (
                len(checks) != len(r.GRID)
                or subset.duplicated(["test", "schedule"]).any()
                or len(subset) != len(r.GRID) * (2 if date == "both" else 1)
            ):
                raise ValueError("Missing date or schedule")
            rows.append(
                {
                    "mode": mode,
                    "date": date,
                    "schedules": len(checks),
                    "timing": checks.timing.sum(),
                    "learning": checks.learning.sum(),
                    "joint": checks.all(axis=1).sum(),
                }
            )
    return pd.DataFrame(rows)


def score(folder):
    tables, models = y.freeze(folder)
    for key, frame in tables.items():
        if (y.LOCK / (key + ".csv")).read_bytes() != v.csv(frame).encode():
            raise ValueError("Family lock changed")
    previous = old.checked(folder)
    outputs = {}
    parts = []
    for date in t.FIELDS:
        scores, outputs["fields_" + date] = date_scores(
            folder, date, models[date], previous[date]
        )
        parts.append(scores)
    full = pd.concat(parts, ignore_index=True)
    outputs["grid"] = full
    outputs["counts"] = counts(full)
    outputs["decision"] = full[full.selected | full.schedule.isin([*r.BASE, r.EVEN])]
    return outputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=t.DEFAULT)
    p.add_argument("--out", type=Path, default=Path("runs/night/yield-score"))
    args = p.parse_args()
    tables = score(args.data)
    v.write(tables, args.out)
    print(tables["counts"].to_string(index=False))


if __name__ == "__main__":
    main()
