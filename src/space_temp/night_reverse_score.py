"""Score the frozen two-way time grid without selecting a schedule on either test."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_horizon as h
from . import night_reverse as rev
from . import night_slots as s
from . import night_teague as t
from . import night_visit as v
from . import night_visit_score as scores

MODES = ("current_cells", "consecutive")


def checked(folder):
    locks, models = rev.freeze(folder)
    for key, df in locks.items():
        if (rev.LOCK / (key + ".csv")).read_bytes() != v.csv(df).encode():
            raise ValueError(f"Changed {key} fingerprint")
    return models


def field_scores(date, run, family, terminal):
    names = list(run.forecasts)
    meta = run.view.meta
    stable = dict.fromkeys(meta.movie.unique())
    ranks = scores.evaluate(24, run, terminal, stable, run.forecasts, modes=MODES)
    fields = []
    for mode in MODES:
        items = s.attach(family, meta, terminal, mode == "consecutive")
        for movie, part in items.groupby("movie"):
            index = ranks[(ranks["mode"] == mode) & (ranks.movie == movie)]
            if (
                len(index) != 3
                or set(index.marker) != set(t.MARKERS)
                or index.units.nunique() != 1
            ):
                raise ValueError("Incomplete rank result")
            picks = part[["pick_" + k for k in names]].to_numpy() <= 3
            if not (picks.sum(axis=0) == 3).all():
                raise ValueError("Missing family choice")
            outcome = part.value.to_numpy()[:, None]
            fields.append(
                pd.DataFrame(
                    {
                        "test": date,
                        "mode": mode,
                        "movie": movie,
                        "method": names,
                        "units": int(index.units.iloc[0]),
                        "rank_score": index[names]
                        .mean(axis=0, skipna=False)
                        .to_numpy(),
                        "hits": (picks & (outcome >= 0.75)).sum(axis=0),
                        "lost": (picks & np.isnan(outcome)).sum(axis=0),
                    }
                )
            )
    return pd.concat(fields, ignore_index=True)


def compare(fields, expected):
    """Both controls must be beaten, with field-level safeguards for each."""
    if (
        fields.movie.nunique() != expected
        or fields.duplicated(["movie", "method"]).any()
    ):
        raise ValueError("Unexpected fields")
    rank = fields.pivot(index="method", columns="movie", values="rank_score")
    hits = fields.pivot(index="method", columns="movie", values="hits")
    if hits.isna().any().any() or not set(rev.BASE).issubset(rank.index):
        raise ValueError("Incomplete comparisons")
    summary = pd.DataFrame(
        {
            "rank_score": rank.mean(axis=1, skipna=False),
            "hits": hits.sum(axis=1),
            "lost": fields.groupby("method").lost.sum(),
        }
    )
    dr = [rank - rank.loc[key] for key in rev.BASE]
    dh = [hits - hits.loc[key] for key in rev.BASE]
    summary["min_rank_gain"] = np.minimum(*[d.mean(axis=1, skipna=False) for d in dr])
    summary["fewest_field_wins"] = np.minimum(*[(d > 0).sum(axis=1) for d in dr])
    summary["min_hit_gain"] = np.minimum(*[d.sum(axis=1) for d in dh])
    summary["worst_field_gain"] = np.minimum(*[d.min(axis=1) for d in dh])
    summary["rank_pass"] = (summary.min_rank_gain >= 0.03) & (
        summary.fewest_field_wins > expected / 2
    )
    summary["choice_pass"] = (summary.min_hit_gain >= 2) & (
        summary.worst_field_gain >= 0
    )
    return summary.reset_index()


def summaries(fields):
    results = []
    for (date, mode), part in fields.groupby(["test", "mode"]):
        out = compare(part, t.FIELDS[date])
        if set(out.method) != set(rev.GRID) | set(rev.BASE):
            raise ValueError("Incorrect schedule set")
        results.append(out.assign(test=date, mode=mode))
    table = pd.concat(results, ignore_index=True)
    rows = []
    for mode in MODES:
        grid = table[(table["mode"] == mode) & table.method.isin(rev.GRID)]
        for scope in [*t.FIELDS, "both"]:
            part = grid if scope == "both" else grid[grid.test == scope]
            if len(part) != len(rev.GRID) * (2 if scope == "both" else 1):
                raise ValueError("Missing schedule or date")
            checks = part.groupby("method")[["rank_pass", "choice_pass"]].all()
            rows.append(
                {
                    "mode": mode,
                    "test": scope,
                    "schedules": len(checks),
                    "ranking": checks.rank_pass.sum(),
                    "choice": checks.choice_pass.sum(),
                    "joint": checks.all(axis=1).sum(),
                }
            )
    return table, pd.DataFrame(rows)


def score(folder):
    models = checked(folder)
    all_fields = pd.concat(
        [
            field_scores(date, run, family, h.endpoints(folder, date))
            for date, (run, family) in models.items()
        ],
        ignore_index=True,
    )
    table, count = summaries(all_fields)
    return {
        "decision": table[table.method.isin([*rev.BASE, rev.EVEN])],
        "counts": count,
        "grid": table,
        **{"fields_" + date: all_fields[all_fields.test == date] for date in t.FIELDS},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=t.DEFAULT)
    p.add_argument("--out", type=Path, default=Path("runs/night/reverse-score"))
    args = p.parse_args()
    tables = score(args.data)
    v.write(tables, args.out)
    print(tables["counts"].to_string(index=False))


if __name__ == "__main__":
    main()
