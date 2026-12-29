"""Reserve a few follow-up slots per field, then count useful, lost and missed visits."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_family
from . import night_horizon as h
from . import night_swap as swap
from . import night_teague as t
from . import night_visit as visit

LOCK = Path("results/night/slots/predictions.csv")
SIMPLE = ["tracking", "current", "size"]
MODELS = ["ordered", "selected5"]
RULES = [*SIMPLE, *MODELS, "selected5_local"]
KEY = ["movie", "well", "root"]


def priorities(meta, forecasts, rules=RULES, expected=t.TEST):
    if not meta.columns.isin(
        ["date", "movie", "well", "cell", "root", "donor", "visible"]
    ).all():
        raise ValueError("Unexpected cutoff metadata")
    if (
        expected not in t.FIELDS
        or set(meta.date) != {expected}
        or meta.duplicated(["movie", "cell"]).any()
    ):
        raise ValueError("Expected unique held-out cells")
    inputs = meta[KEY].copy()
    for name in rules:
        if name != "size":
            inputs[name] = forecasts[name][:, t.MARKERS.index("ISL1")]
            if not np.isfinite(inputs[name]).all():
                raise ValueError("Missing forecast")
    family = inputs.groupby(KEY, as_index=False).mean()
    family["size"] = inputs.groupby(KEY).size().to_numpy()
    rng = np.random.default_rng(534821)
    family["tie"] = rng.permutation(len(family))
    catalogs = []
    for method in rules:
        ordered = family.sort_values(
            ["movie", method, "tie"], ascending=[True, False, True]
        )
        family["pick_" + method] = ordered.groupby("movie").cumcount() + 1
        for movie, field in ordered.groupby("movie"):
            if len(field) < 5:
                raise ValueError("Insufficient eligible families")
            members = field[["root", "size"]].copy()
            members["utility"] = field[method]
            token = hashlib.sha256(visit.csv(members).encode()).hexdigest()
            catalogs.append(
                {
                    "movie": movie,
                    "method": method,
                    "eligible": len(field),
                    "cells": field["size"].sum(),
                    "sha256": token,
                }
            )
    return family, pd.DataFrame(catalogs)


def attach(families, meta, terminal, strict):
    outcomes = h.attach(meta, h.descendants(terminal, swap.HOUR, strict=strict))
    grouped = (
        meta[KEY].assign(value=outcomes.ISL1).groupby(KEY, as_index=False).value.mean()
    )
    result = families.merge(grouped, on=KEY, how="left", validate="one_to_one")
    if not result[KEY].equals(families[KEY]):
        raise ValueError("Changed the eligibility roster")
    return result


def counts(frame, budget, threshold):
    fields = []
    pairs = []
    for (movie, well), f in frame.groupby(["movie", "well"]):
        hit = f.value >= threshold
        lost = f.value.isna()
        if budget > len(f):
            raise ValueError("Too few families")
        info = {"movie": movie, "well": well, "sites": budget, "threshold": threshold}
        picked = {m: f["pick_" + m] <= budget for m in RULES}
        for name, index in picked.items():
            if index.sum() != budget:
                raise ValueError("A slot is missing")
            fields.append(
                {
                    **info,
                    "method": name,
                    "eligible": len(f),
                    "slots": budget,
                    "hits": (hit & index).sum(),
                    "lost": (lost & index).sum(),
                    "available": hit.sum(),
                    "random": budget * hit.mean(),
                    "max_hits": min(budget, hit.sum()),
                }
            )
        for model in MODELS:
            for old in SIMPLE:
                now, prior = picked[model], picked[old]
                pairs.append(
                    {
                        **info,
                        "model": model,
                        "against": old,
                        "same": (now & prior).sum(),
                        "gained": (hit & now & ~prior).sum(),
                        "missed": (hit & ~now & prior).sum(),
                        "gain": (hit & now).sum() - (hit & prior).sum(),
                    }
                )
    return pd.DataFrame(fields), pd.DataFrame(pairs)


def decisions(summary, pairs):
    result = []
    for mode, table in summary.groupby("mode"):
        main = table[(table.sites == 3) & (table.threshold == 0.75)].set_index("method")
        tests = pairs[
            (pairs["mode"] == mode) & (pairs.sites == 3) & (pairs.threshold == 0.75)
        ]
        if not (main.slots == 18).all() or len(main) != len(RULES) or len(tests) != 36:
            raise ValueError("Expected all six fields and six policies")
        for model in MODELS:
            subset = tests[tests.model == model]
            gain = main.loc[model, "hits"] - main.loc[SIMPLE, "hits"]
            by_well = subset.groupby(["against", "well"]).gain.sum()
            leave = subset.against.map(gain) - subset.gain
            passed = bool(
                (gain >= 2).all()
                and (by_well >= 0).all()
                and main.loc[model, "hits"] > main.loc[model, "random"]
            )
            result.append(
                {
                    "mode": mode,
                    "model": model,
                    "worst_margin": gain.min(),
                    "worst_well": by_well.min(),
                    "worst_omission": leave.min(),
                    "passed": passed,
                    "stable": passed and bool((leave > 0).all()),
                }
            )
    return pd.DataFrame(result)


def evaluate(frame_by_mode):
    fields = []
    contrasts = []
    for mode, frame in frame_by_mode.items():
        for threshold in (0.65, 0.75, 0.85):
            for n in range(1, 6):
                score, pairs = counts(frame, n, threshold)
                fields.append(score.assign(mode=mode))
                contrasts.append(pairs.assign(mode=mode))
    rows = pd.concat(fields, ignore_index=True)
    pairs = pd.concat(contrasts, ignore_index=True)
    summary = rows.groupby(["mode", "threshold", "sites", "method"], as_index=False)[
        ["eligible", "slots", "available", "hits", "lost", "random", "max_hits"]
    ].sum()
    decisions_frame = decisions(summary, pairs)
    main = (rows.threshold == 0.75) & (rows.sites == 3)
    return {
        "fields": rows[main],
        "summary": summary,
        "pairs": pairs[(pairs.threshold == 0.75) & (pairs.sites == 3)],
        "decision": decisions_frame,
    }


def run(folder, score=False, lock=LOCK):
    replay = night_family.checked(folder)
    meta = replay.view.meta
    families, digest = priorities(meta, replay.forecasts)
    if not score:
        return {"predictions": digest}
    if lock.read_bytes() != visit.csv(digest).encode():
        raise ValueError("Reserved slots changed")
    terminal = h.endpoints(folder, t.TEST)
    return evaluate(
        {
            m: attach(families, meta, terminal, m == "continuous")
            for m in ["original", "continuous"]
        }
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=t.DEFAULT)
    p.add_argument("--score", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    tables = run(args.data, args.score)
    out = args.out or Path("runs/night") / ("slots-score" if args.score else "slots")
    visit.write(tables, out)
    if args.score:
        print(
            tables["summary"]
            .query("threshold==.75 and sites==3")
            .to_string(index=False)
        )
        print(tables["decision"].to_string(index=False))
    else:
        print(tables["predictions"].groupby("method")[["cells", "eligible"]].sum())


if __name__ == "__main__":
    main()
