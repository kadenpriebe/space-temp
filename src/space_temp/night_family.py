"""Compare predictions within and between observed stem-cell families at hour 24."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_horizon as h
from . import night_swap as swap
from . import night_teague as t
from . import night_visit as visit

METHODS = [
    "tracking",
    "current",
    "ordered",
    "ordered_local",
    "selected5",
    "selected5_local",
]


def agree(values):
    """Column zero is the outcome. Count true ties and award half for prediction ties."""
    if not np.isfinite(values).all():
        raise ValueError("Only complete pairs may be compared")
    left, right = np.triu_indices(len(values), 1)
    delta = values[left] - values[right]
    ordered = delta[:, 0] != 0
    correct = np.sign(delta[ordered, 0, None]) * np.sign(delta[ordered, 1:])
    return (1 + correct) / 2, len(delta) - ordered.sum()


def pair_units(meta, truth, predictions, mode):
    """Store counts and comparison totals privately, never individual assignments."""
    rows = []
    if not meta[["movie", "cell"]].equals(truth[["movie", "cell"]]):
        raise ValueError("Outcome alignment changed")
    coverage = []
    for movie, field in meta.groupby("movie"):
        well = field.well.iloc[0]
        valid = field.loc[truth.loc[field.index, "matches"] > 0]

        def census(part):
            sizes = part.groupby("root").size()
            return (
                len(part),
                len(sizes),
                int((sizes >= 2).sum()),
                int((sizes * (sizes - 1) // 2).sum()),
            )

        coverage.append([mode, movie, well, *census(field), *census(valid)])
        for j, marker in enumerate(t.MARKERS):
            values = pd.DataFrame(
                {
                    "truth": truth.loc[valid.index, marker],
                    **{m: predictions[m][valid.index, j] for m in METHODS},
                },
                index=valid.index,
            )
            grouped = values.groupby(valid.root)
            for _, unit in grouped:
                if len(unit) >= 2:
                    scores, ties = agree(unit.to_numpy())
                    rows.append(
                        [
                            mode,
                            "within",
                            movie,
                            well,
                            marker,
                            len(scores),
                            ties,
                            *scores.sum(axis=0),
                        ]
                    )
            scores, ties = agree(grouped.mean().to_numpy())
            rows.append(
                [
                    mode,
                    "between",
                    movie,
                    well,
                    marker,
                    len(scores),
                    ties,
                    *scores.sum(axis=0),
                ]
            )
    return (
        pd.DataFrame(
            rows,
            columns=[
                "mode",
                "comparison",
                "movie",
                "well",
                "marker",
                "pairs",
                "ties",
                *METHODS,
            ],
        ),
        pd.DataFrame(
            coverage,
            columns=[
                "mode",
                "movie",
                "well",
                "eligible",
                "families",
                "multi",
                "possible",
                "observed",
                "retained",
                "multi_retained",
                "scored",
            ],
        ),
    )


def rollup(groups):
    valid = groups[groups.pairs > 0]
    rates = valid[METHODS].div(valid.pairs, axis=0)
    index = [valid.well, valid.marker]
    means = rates.groupby(index).mean()
    all_units = pd.MultiIndex.from_product(
        [sorted(groups.well.unique()), t.MARKERS], names=["well", "marker"]
    )
    if set(means.index) != set(all_units) or len(means) != 6:
        raise ValueError("Missing well or marker")
    by_field = rates.groupby([*index, valid.movie]).mean()
    lines = []

    def emit(name, series):
        lines.append({"scope": name, **series.to_dict()})

    emit("all", means.mean())
    for key, g in means.groupby(level="well"):
        emit(f"well{key}", g.mean())
    for key, g in means.groupby(level="marker"):
        emit(key, g.mean())
    emit("field", by_field.groupby(level=["well", "marker"]).mean().mean())
    emit("pooled", valid[METHODS].sum() / valid.pairs.sum())
    for movie in sorted(groups.movie.unique()):
        left = valid[valid.movie != movie]
        remaining = (
            rates.loc[left.index]
            .groupby([left.well, left.marker])
            .mean()
            .reindex(all_units)
        )
        emit(f"omit_{movie}", remaining.mean(skipna=False))
    return pd.DataFrame(lines)


def decide(rows, units, model):
    scores = rows.set_index("scope")
    n = units[units.pairs > 0].groupby(["well", "marker"]).size()
    enough = len(n) == 6 and n.min() >= 10
    passed = bool(scores.loc["all", model] >= 0.55)
    stable = True
    for other in ["current", model + "_local"]:
        delta = scores[model] - scores[other]
        passed = (
            passed
            and delta["all"] >= 0.03
            and (delta.loc[["well1", "well2"]] > 0).all()
            and (delta.loc[list(t.MARKERS)] > 0).sum() >= 2
        )
        stable = stable and (delta.loc[delta.index.str.startswith("omit_")] > 0).all()
    return {
        "model": model,
        "min_families": n.min() if len(n) == 6 else 0,
        "status": ("pass" if passed else "miss") if enough else "inconclusive",
        "stable": bool(enough and passed and stable),
    }


def checked(folder, lock=swap.LOCK):
    tables, run, _ = swap.freeze(folder)
    for key in ["assignments", "predictions"]:
        if (lock / f"{key}.csv").read_bytes() != visit.csv(tables[key]).encode():
            raise ValueError("Frozen inputs changed")
    return run


def run(folder):
    replay = checked(folder)
    terminal = h.endpoints(folder, t.TEST)
    covers, counts, scores, decisions = [], [], [], []
    for mode in ["original", "continuous"]:
        truth = h.attach(
            replay.view.meta,
            h.descendants(terminal, swap.HOUR, strict=mode == "continuous"),
        )
        units, roster = pair_units(replay.view.meta, truth, replay.forecasts, mode)
        covers.append(roster)
        for comp, g in units.groupby("comparison"):
            report = rollup(g)
            scores.append(report.assign(mode=mode, comparison=comp))
            if comp == "within":
                decisions.extend(
                    {"mode": mode, **decide(report, g, model)}
                    for model in swap.HISTORIES
                )
            counts.append(
                g.assign(informative=g.pairs.gt(0).astype(int))
                .groupby(["mode", "comparison", "well", "marker"], as_index=False)[
                    ["pairs", "ties", "informative"]
                ]
                .sum()
            )
    return {
        "coverage": pd.concat(covers),
        "counts": pd.concat(counts),
        "summary": pd.concat(scores),
        "decision": pd.DataFrame(decisions),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=t.DEFAULT)
    p.add_argument("--out", type=Path, default=Path("runs/night/family"))
    args = p.parse_args()
    results = run(args.data)
    visit.write(results, args.out)
    print(results["summary"].query("scope=='all'").round(5).to_string(index=False))
    print(results["decision"].to_string(index=False))


if __name__ == "__main__":
    main()
