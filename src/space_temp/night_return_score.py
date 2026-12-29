"""Test whether earlier errors remain useful four hours later in each organoid."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_return as study

LOCK = Path("results/night/return")
COMPARISONS = ("two", "current", "other")
GROUPS = ("original", "ablation", "ablation_palbociclib")


def verify(history, predictions, folder):
    for name, table in [("history", history), ("predictions", predictions)]:
        if (folder / f"{name}.csv").read_bytes() != table.to_csv(
            index=False, float_format="%.10f", lineterminator="\n"
        ).encode():
            raise ValueError(f"Published {name} changed before scoring")


def measure(docs, locks, forecasts):
    results = []
    for item in locks.itertuples():
        frame, norm = forecasts[item.movie]
        if study.fingerprint(frame, norm) != item.sha256:
            raise ValueError("Late forecast changed")
    for item in locks.itertuples():
        frame, norm = forecasts[item.movie]
        labels = study.outcomes(docs[item.movie][2], study.NOW, frame, norm)
        keep = labels.status.eq("ok")
        errors = {}
        for method in study.MODELS:
            delta = labels.future[keep] - frame.loc[keep, method]
            errors[method] = np.mean(np.abs(delta)) if keep.any() else np.nan
        missed = {
            key: labels.status.eq(key).sum()
            for key in [
                "ended_or_missing_link",
                "division_or_branch",
                "merged",
                "missing_target",
            ]
        }
        if sum(missed.values()) + keep.sum() != len(frame):
            raise ValueError("Unrecognized outcome")
        observed = (
            np.median(labels.future[keep] - frame.loc[keep, "two"])
            if keep.any()
            else np.nan
        )
        results.append(
            {
                "movie": item.movie,
                "condition": item.condition,
                "date": item.date,
                "forecasts": len(frame),
                "retained": keep.sum(),
                **missed,
                "practice_shift": item.own_error,
                "later_shift": observed,
                **errors,
            }
        )
    return pd.DataFrame(results)


def summarize(rows):
    output = []
    for group in ("all", *GROUPS):
        part = rows if group == "all" else rows.loc[rows.condition == group]
        scored = part.loc[part.retained > 0]
        for weight in ("movie", "date", "track"):
            result = {
                "group": group,
                "weight": weight,
                "eligible_movies": len(part),
                "forecasts": part.forecasts.sum(),
                "movies": len(scored),
                "dates": scored.date.nunique(),
                "retained": scored.retained.sum(),
            }
            for method in study.MODELS:
                if scored.empty:
                    value = np.nan
                elif weight == "movie":
                    value = scored[method].mean()
                elif weight == "date":
                    value = scored.groupby("date")[method].mean().mean()
                else:
                    value = np.average(scored[method], weights=scored.retained)
                result[method] = value
            output.append(result)
    return pd.DataFrame(output)


def decisions(summary):
    groups = summary[summary.weight == "movie"].set_index("group").loc[list(GROUPS)]
    overall = summary[summary.group == "all"].set_index("weight")
    flags = {
        "dates": bool((groups.dates >= 2).all()),
        "conditions": bool((groups.own < groups.two).all()),
    }
    for method in COMPARISONS:
        flags[f"beats_{method}"] = bool(
            overall.loc["movie", method] > 0
            and overall.loc["movie", "own"] <= 0.95 * overall.loc["movie", method]
            and (overall.own < overall[method]).all()
        )
    return {**flags, "passed": all(flags.values())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", type=Path, default=Path("data/tracks"))
    p.add_argument("--data", type=Path, default=Path("data/perturbations"))
    p.add_argument("--out", type=Path, default=Path("runs/night/return-score"))
    args = p.parse_args()
    docs = study.load(args.training, args.data)
    history, locks, forecasts = study.freeze(docs)
    study.check(history, Path("results/night"))
    verify(history, locks, LOCK)
    rows = measure(docs, locks, forecasts)
    summary = summarize(rows)
    decision = decisions(summary)
    args.out.mkdir(parents=True, exist_ok=True)
    for label, frame in [
        ("movies", rows),
        ("summary", summary),
        ("decision", pd.DataFrame([decision])),
    ]:
        frame.to_csv(args.out / (label + ".csv"), index=False, float_format="%.10f")
    print(summary.round(5).to_string(index=False))
    print(decision)


if __name__ == "__main__":
    main()
