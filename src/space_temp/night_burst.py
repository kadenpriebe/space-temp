"""Freeze a late five-image burst and a spaced schedule at equal reporter count."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_horizon as h
from . import night_slots as slots
from . import night_swap as swap
from . import night_teague as t
from . import night_visit as v

LOCK = Path("results/night/burst")
SPACED = v.ticks(24, swap.PLANS[5])
BURST = np.arange(140, 144)
PRIOR = ["current", "selected5", "direct5", *v.random_schedules()]


def preserved(batch, ticks):
    """Ablate every other past reporter reading before either feature construction."""
    erased = batch.prior.copy()
    mask = np.ones(erased.shape[1], bool)
    mask[ticks] = False
    erased[:, mask] = np.nan
    truncated = v.Panel(batch.view, erased)
    for direct in (False, True):
        if not np.array_equal(
            v.sparse(batch, ticks, direct), v.sparse(truncated, ticks, direct)
        ):
            raise ValueError("An unscheduled reporter reading changed the inputs")


def check(name, records, earlier):
    keys = ["movie", "method"] if name == "slots" else ["block", "method"]
    shared = ["selected5", "current"] if name == "slots" else PRIOR

    def select(frame):
        if name != "slots":
            frame = frame[
                (frame.hour == 24)
                & (frame.cohort == "original")
                & frame.block.isin(["main", "random"])
            ]
        return frame[frame.method.isin(shared)].set_index(keys).sort_index()

    a, b = select(records), select(earlier)
    if len(a) != len(shared) * (6 if name == "slots" else 1) or not a.equals(b):
        raise ValueError(f"Prior {name} results changed")


def freeze(folder):
    source, _ = swap.inputs(folder, t.TRAIN)
    target, _ = swap.inputs(folder, t.TEST)
    labels = v.examples({24: source.view}, h.endpoints(folder, t.TRAIN))[24]
    main, random = {}, {}
    for date, batch in [(t.TRAIN, source), (t.TEST, target)]:
        graphs = t.graphs(folder, date, h.cutoff(24))
        for offsets in (SPACED, BURST):
            v.erased_check(graphs, batch, offsets)
            preserved(batch, offsets)

    def fit(left, right):
        return v.shared(left[labels.index], labels.truth, labels.fields, right)

    main["current"] = fit(source.current, target.current)
    for key, idx in [("spaced", SPACED), ("burst", BURST)]:
        prior = "selected5" if key == "spaced" else "burst_summary"
        raw = "direct5" if key == "spaced" else "burst_direct"
        main[prior] = fit(v.sparse(source, idx), v.sparse(target, idx))
        main[raw] = fit(v.sparse(source, idx, True), v.sparse(target, idx, True))
    for name, steps in v.random_schedules().items():
        ticks = v.ticks(24, steps)
        random[name] = fit(v.sparse(source, ticks), v.sparse(target, ticks))
    replay = v.Replay(target.view, main, {}, random, v.complete(target, swap.PLANS, 24))
    predictions = pd.DataFrame(v.fingerprints(replay, 24, "original"))
    check("forecasts", predictions, pd.read_csv(v.DEFAULT / "predictions.csv"))
    all_forecasts = {**main, **random}
    family, choices = slots.priorities(
        target.view.meta, all_forecasts, rules=list(all_forecasts)
    )
    check("slots", choices, pd.read_csv(slots.LOCK))
    availability = []
    for k, ticks in [("spaced", SPACED), ("burst", BURST)]:
        for field, rows in target.view.meta.groupby("movie"):
            x = target.prior[rows.index][:, ticks]
            availability.append(
                {
                    "movie": field,
                    "schedule": k,
                    "eligible": len(x),
                    "complete": np.isfinite(x).all(axis=1).sum(),
                    "missing": np.isnan(x).sum(),
                }
            )
    return (
        {
            "predictions": predictions,
            "choices": choices,
            "availability": pd.DataFrame(availability),
        },
        replay,
        family,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=t.DEFAULT)
    parser.add_argument("--out", type=Path, default=Path("runs/night/burst"))
    args = parser.parse_args()
    tables, _, _ = freeze(args.data)
    v.write(tables, args.out)
    print(
        tables["availability"]
        .groupby("schedule")[["eligible", "complete", "missing"]]
        .sum()
    )


if __name__ == "__main__":
    main()
