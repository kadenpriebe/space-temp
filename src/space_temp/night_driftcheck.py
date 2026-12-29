"""Stress-test a movie-wide brightness correction on the nine WKS220 fields."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_return as revisit
from .night_return_score import verify
from .temporal import perturbations as pm

LOCK = Path("results/night/driftcheck")
METHODS = ["primary", "current", "other", "two", "two_own", "early"]


def load(folder):
    docs = {}
    for name, spec in sorted(pm.RECORDINGS.items()):
        if not name.startswith("WKS220"):
            continue
        content = (folder / name).read_bytes()
        pm.verify(name, content)
        doc = json.loads(content)
        if not 11.9 <= doc["image_resolution"]["t_m"] <= 12.1:
            raise ValueError("Check frame spacing")
        docs[Path(name).stem] = (spec.condition, doc)
    return docs


def offsets(history):
    rows = (
        history.groupby(["movie", "condition"])[["current", "two"]].mean().reset_index()
    )
    early = (
        history[history.stop < max(revisit.PRACTICE)].groupby("movie").current.mean()
    )
    rows["early"] = rows.movie.map(early)
    rows["other"] = [
        rows.loc[
            (rows.condition == r.condition) & (rows.movie != r.movie), "current"
        ].mean()
        for r in rows.itertuples()
    ]
    return rows.set_index("movie").fillna(0)


def freeze(docs):
    history = pd.DataFrame(
        [
            {"movie": m, "condition": c, **revisit.practice(doc, t)}
            for m, (c, doc) in docs.items()
            for t in revisit.PRACTICE
        ]
    )
    shifts = offsets(history)
    predictions = {}
    records = []
    for m, (condition, doc) in docs.items():
        q, norm = revisit.roster(doc, revisit.NOW)
        correction = shifts.loc[m]
        q["primary"] = q.current + correction.current / 2
        q["other"] = q.current + correction.other / 2
        q["early"] = q.current + correction.early / 2
        q["two_own"] = q.two + correction.two / 2
        if not np.isfinite(q[METHODS].to_numpy(dtype=float)).all():
            raise ValueError("Invalid forecast")
        body = q.sort_values("point")[["point", *METHODS]].to_csv(
            index=False, float_format="%.12g", lineterminator="\n"
        )
        digest = hashlib.sha256((f"{norm:.12g}\n" + body).encode()).hexdigest()
        predictions[m] = (q, norm)
        records.append(
            {
                "movie": m,
                "condition": condition,
                "forecasts": len(q),
                "shift": correction.current / 2,
                "other_shift": correction.other / 2,
                "sha256": digest,
            }
        )
    return history, pd.DataFrame(records), predictions


def measure(docs, forecasts):
    rows = []
    for m, (table, norm) in forecasts.items():
        c, doc = docs[m]
        labels = revisit.outcomes(doc, revisit.NOW, table, norm)
        keep = labels.status.eq("ok")
        record = {
            "movie": m,
            "condition": c,
            "forecasts": len(table),
            "retained": keep.sum(),
            "lost": (~keep).sum(),
        }
        for model in METHODS:
            record[model] = (
                (table.loc[keep, model] - labels.future[keep]).abs().mean()
                if keep.any()
                else np.nan
            )
        rows.append(record)
    return pd.DataFrame(rows)


def summarize(rows):
    kept = rows[rows.retained > 0]
    means = (
        kept.groupby("condition")[METHODS]
        .mean()
        .reindex(sorted(rows.condition.unique()))
    )
    result = []

    def enter(name, values, subset):
        result.append(
            {
                "group": name,
                "fields": len(subset),
                "retained": subset.retained.sum(),
                **values.to_dict(),
            }
        )

    for key, values in means.iterrows():
        enter(key, values, kept[kept.condition == key])
    enter("condition", means.mean(skipna=False), kept)
    enter("field", kept[METHODS].mean(), kept)
    enter(
        "track",
        kept[METHODS].mul(kept.retained, axis=0).sum() / kept.retained.sum(),
        kept,
    )
    return pd.DataFrame(result).set_index("group")


def evaluate(rows):
    table = summarize(rows)
    per = table.loc[rows.condition.unique()]
    flags = {
        "fields": bool(len(per) == 3 and (per.fields >= 2).all()),
        "groups": bool((per.primary < per.current).all()),
    }
    for method in ["current", "other"]:
        flags[method] = bool(
            table.loc["condition", method] > 0
            and table.loc["condition", "primary"]
            <= 0.95 * table.loc["condition", method]
            and table.loc["track", "primary"] < table.loc["track", method]
        )
    flags["passed"] = all(flags.values())
    omit = []
    for m in sorted(rows.movie):
        without = rows[rows.movie != m]
        if without.condition.nunique() != len(per):
            raise ValueError("Omitting a field would remove a condition")
        scores = summarize(without).loc["condition", METHODS]
        omit.append({"omitted": m, **scores.to_dict()})
    return {
        "movies": rows,
        "summary": table.reset_index(),
        "decision": pd.DataFrame([flags]),
        "leaveout": pd.DataFrame(omit),
    }


def run(docs, score=False, lock=LOCK):
    history, names, predictions = freeze(docs)
    if not score:
        return {"history": history, "predictions": names}
    verify(history, names, lock)
    return evaluate(measure(docs, predictions))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/perturbations"))
    p.add_argument("--score", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    out = args.out or Path("runs/night") / (
        "driftcheck-score" if args.score else "driftcheck"
    )
    outputs = run(load(args.data), args.score)
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in outputs.items():
        frame.to_csv(out / (name + ".csv"), index=False, float_format="%.10f")
    if args.score:
        print(outputs["summary"].round(6).to_string(index=False))
        print(outputs["decision"])
    else:
        print(
            outputs["predictions"].groupby("condition").forecasts.agg(["count", "sum"])
        )


if __name__ == "__main__":
    main()
