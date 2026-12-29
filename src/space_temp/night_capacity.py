"""Trade the four extra images for additional follow-up slots, holding ranks fixed."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_agreement as a
from . import night_horizon as h
from . import night_reverse as rev
from . import night_reverse_score as reverse
from . import night_slots as s
from . import night_swap as swap
from . import night_teague as t
from . import night_visit as v

SPACED = rev.schedule(swap.PLANS[5])
FOCUS = (*rev.BASE, rev.EVEN, SPACED)
BUDGETS = (3, 4, 5, 6)
KEYS = ["test", "mode", "movie", "method"]


def count(order, value, complete, budget):
    """Order and follow-up are separate. Never backfill a missing outcome."""
    if (
        budget < 1
        or len(value) < budget
        or order.ndim != 2
        or value.ndim != 1
        or len(order) != len(value)
        or value.shape != complete.shape
        or complete.dtype != bool
        or not (np.sort(order, axis=0) == np.arange(1, len(order) + 1)[:, None]).all()
    ):
        raise ValueError("Need enough families and a full ranking per method")
    if np.any(complete & np.isnan(value)) or np.any((value < 0) | (value > 1)):
        raise ValueError("Inconsistent family outcomes")
    chosen = order <= budget
    success = value >= 0.75
    return {
        "hits": chosen[success].sum(axis=0),
        "complete_hits": chosen[success & complete].sum(axis=0),
        "lost": chosen[np.isnan(value)].sum(axis=0),
        "incomplete": chosen[~complete].sum(axis=0),
    }


def field_scores(date, run, families, terminal):
    meta = run.view.meta
    names = list(run.forecasts)
    if set(names) != set(rev.GRID) | set(rev.BASE) or set(meta.date) != {date}:
        raise ValueError("Unexpected prediction set")
    a.forecast_means(meta, run.forecasts, families)
    sizes = terminal.groupby("movie").registered.sum()
    rows = []
    for mode in reverse.MODES:
        cells = h.attach(meta, h.descendants(terminal, 24, mode == "consecutive"))
        y = a.family_targets(meta, cells, families, sizes)
        complete = (
            meta[s.KEY].assign(found=cells.matches.gt(0)).groupby(s.KEY).found.all()
        )
        if not complete.index.equals(families.set_index(s.KEY).index):
            raise ValueError("Incomplete roster")
        for movie, part in families.groupby("movie"):
            idx = np.flatnonzero(families.movie == movie)
            for k in BUDGETS:
                methods = names if k == 3 else ["current"]
                order = part[["pick_" + m for m in methods]].to_numpy()
                scores = count(order, y[idx], complete.to_numpy()[idx], k)
                shared = (order <= k) & (part["pick_" + SPACED].to_numpy() <= 3)[
                    :, None
                ]
                scores["shared_choices"] = shared.sum(axis=0)
                scores["shared_hits"] = shared[y[idx] >= 0.75].sum(axis=0)
                rows.append(
                    pd.DataFrame(
                        dict(
                            test=date,
                            mode=mode,
                            movie=movie,
                            method=methods,
                            slots=k,
                            **scores,
                        )
                    )
                )
    return pd.concat(rows, ignore_index=True)


def passes(candidates, current, burst):
    """Require two additional hits per date and no field losses vs either control."""
    if candidates.isna().any().any() or not all(
        c.index.equals(candidates.index) and c.notna().all() for c in (current, burst)
    ):
        raise ValueError("All methods need the same fields")
    return candidates.ge(np.maximum(current, burst), axis=0).all(axis=0) & (
        candidates.sum() >= max(current.sum(), burst.sum()) + 2
    )


def sensitivity(fields):
    rows = []
    for mode, follow in fields.groupby("mode"):
        for metric in ("hits", "complete_hits"):
            for k in BUDGETS:
                checks, gains = {}, {}
                for date, data in follow.groupby("test"):
                    three = data[data.slots == 3].pivot(
                        index="movie", columns="method", values=metric
                    )
                    current = (
                        data[(data.slots == k) & (data.method == "current")]
                        .set_index("movie")[metric]
                        .sort_index()
                    )
                    if len(three) != t.FIELDS[date]:
                        raise ValueError("Missing fields")
                    checks[date] = passes(
                        three[list(rev.GRID)], current, three["burst_direct"]
                    )
                    gains[date] = three[list(rev.GRID)].sum() > max(
                        current.sum(), three["burst_direct"].sum()
                    )
                if set(checks) != set(t.FIELDS):
                    raise ValueError("Missing date")
                checks["both"] = checks[t.TRAIN] & checks[t.TEST]
                gains["both"] = gains[t.TRAIN] & gains[t.TEST]
                for date, mask in checks.items():
                    rows.append(
                        {
                            "mode": mode,
                            "metric": metric,
                            "current_slots": k,
                            "test": date,
                            "schedules": len(mask),
                            "passed": int(mask.sum()),
                            "more_hits": int(gains[date].sum()),
                        }
                    )
    return pd.DataFrame(rows)


def verify(fields, totals, reference=a.REFERENCE):
    old = pd.concat(
        [
            pd.read_csv(reference / f"fields_{date}.csv", dtype={"test": str})
            for date in t.FIELDS
        ]
    )

    def baseline(frame):
        return frame.set_index(KEYS, verify_integrity=True)[
            ["hits", "lost"]
        ].sort_index()

    if not baseline(fields[fields.slots == 3]).equals(baseline(old)):
        raise ValueError("Earlier three-slot results changed")
    previous = pd.read_csv(reference / "counts.csv")
    keys = ["mode", "test"]
    original = totals[(totals.metric == "hits") & (totals.current_slots == 3)]
    if (
        not original.set_index(keys)["passed"]
        .sort_index()
        .equals(previous.set_index(keys)["choice"].sort_index())
    ):
        raise ValueError("Earlier grid decisions changed")


def run(folder):
    models = reverse.checked(folder)
    fields = pd.concat(
        [
            field_scores(date, replay, family, h.endpoints(folder, date))
            for date, (replay, family) in models.items()
        ],
        ignore_index=True,
    )
    grid = sensitivity(fields)
    verify(fields, grid)
    focus = fields[fields.method.isin(FOCUS)]
    totals = focus.groupby(["test", "mode", "method", "slots"], as_index=False).agg(
        fields=("movie", "size"),
        allocated=("slots", "sum"),
        hits=("hits", "sum"),
        complete_hits=("complete_hits", "sum"),
        lost=("lost", "sum"),
        incomplete=("incomplete", "sum"),
        shared_choices=("shared_choices", "sum"),
        shared_hits=("shared_hits", "sum"),
    )
    return {"fields": focus, "summary": totals, "grid": grid}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=t.DEFAULT)
    p.add_argument("--out", type=Path, default=Path("runs/night/capacity"))
    args = p.parse_args()
    tables = run(args.data)
    v.write(tables, args.out)
    print(tables["summary"].to_string(index=False))


if __name__ == "__main__":
    main()
