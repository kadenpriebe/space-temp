"""Resolve the three-slot and marker comparisons for five spaced or recent images."""

import argparse
from pathlib import Path

import pandas as pd

from . import night_burst as burst
from . import night_horizon as h
from . import night_slots as s
from . import night_teague as t
from . import night_visit as v
from . import night_visit_score as scores

DIRECT = "direct5"
COMPETITORS = ["burst_direct", "current"]


def verify(tables, lock):
    for name in ("choices", "predictions", "availability"):
        if (lock / f"{name}.csv").read_bytes() != v.csv(tables[name]).encode():
            raise ValueError(f"Changed {name}")


def fields(families, methods):
    rows = []
    for (movie, well), field in families.groupby(["movie", "well"]):
        for model in methods:
            picked = field.loc[field["pick_" + model] <= 3, "value"]
            if len(picked) != 3:
                raise ValueError("Missing slot")
            rows.append(
                {
                    "movie": movie,
                    "well": well,
                    "method": model,
                    "hits": int((picked >= 0.75).sum()),
                    "lost": picked.isna().sum(),
                    "strict_hits": int((picked >= 0.85).sum()),
                }
            )
    return pd.DataFrame(rows)


def decide(items, correlations):
    results = []
    for mode, group in items.groupby("mode"):
        per = group[group.method.isin([DIRECT, *COMPETITORS])]
        table = per.pivot(index=["movie", "well"], columns="method", values="hits")
        if table.shape != (6, 3) or table.isna().any().any():
            raise ValueError("Every schedule must use all six fields")
        summary = correlations[correlations["mode"] == mode].set_index("scope")
        for other in COMPETITORS:
            delta = table[DIRECT] - table[other]
            gains = summary[DIRECT] - summary[other]
            well = delta.groupby("well").sum()
            if set(well.index) != {1, 2}:
                raise ValueError("Wrong wells")
            results.append(
                {
                    "mode": mode,
                    "against": other,
                    "hit_gain": delta.sum(),
                    "min_well": well.min(),
                    "min_omit": delta.sum() - delta.max(),
                    "hit_gate": bool(delta.sum() >= 2 and well.min() >= 0),
                    "rank_gain": gains["all"],
                    "min_well_rank": gains.loc[["well1", "well2"]].min(skipna=False),
                    "rank_gate": bool(
                        gains["all"] >= 0.03
                        and (gains.loc[["well1", "well2"]] > 0).all()
                    ),
                }
            )
    return pd.DataFrame(results)


def score(folder):
    tables, run, family = burst.freeze(folder)
    verify(tables, burst.LOCK)
    terminal = h.endpoints(folder, t.TEST)
    outcomes = {**run.forecasts, **run.random}
    stable = dict.fromkeys(run.view.meta.movie.unique())
    observations = scores.evaluate(
        24, run, terminal, stable, outcomes, modes=("current_cells", "consecutive")
    )
    plotting = scores.summarize(observations)
    details = []
    for mode in ("current_cells", "consecutive"):
        observed = s.attach(family, run.view.meta, terminal, mode == "consecutive")
        details.append(fields(observed, outcomes).assign(mode=mode))
    results = pd.concat(details, ignore_index=True)
    total = results.groupby(["mode", "method"], as_index=False)[
        ["hits", "lost", "strict_hits"]
    ].sum()
    old = pd.read_csv("results/night/slots-score/summary.csv")
    for phase, previous in [
        ("current_cells", "original"),
        ("consecutive", "continuous"),
    ]:
        for name in ("current", "selected5"):
            a = total[(total["mode"] == phase) & (total.method == name)]
            b = old[
                (old["mode"] == previous)
                & old.threshold.eq(0.75)
                & old.sites.eq(3)
                & old.method.eq(name)
            ]
            if any(a[x].item() != b[x].item() for x in ("hits", "lost")):
                raise ValueError("Earlier slot counts changed")
    return {
        "decision": decide(results, plotting),
        "fields": results,
        "summary": total,
        "correlations": plotting,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=t.DEFAULT)
    p.add_argument("--out", type=Path, default=Path("runs/night/burst-score"))
    args = p.parse_args()
    tables = score(args.data)
    v.write(tables, args.out)
    print(tables["decision"].to_string(index=False))


if __name__ == "__main__":
    main()
