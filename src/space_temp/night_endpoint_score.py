"""Score the locked live-to-fixed markers on the second acquisition date."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_endpoint as ep
from . import night_teague as t

LOCK = Path("results/night/endpoint/predictions.csv")
KEYS = ["source", "target", "hours", "required"]


def check(folder, lock=LOCK):
    pred, _ = ep.freeze(folder)
    if not ep.digest(pred).equals(pd.read_csv(lock)):
        raise ValueError("Live-to-fixed predictions do not match the published lock")
    return pred


def field_scores(w, target, pred, source, roster, hours, required):
    obs = (
        pred[(pred.movie == w.movie) & (pred.hours == hours)]
        .set_index("cell")
        .loc[w.ids]
    )
    ok = target.status == "ok"
    values = target.y[ok]
    if len(values) < 2:
        raise ValueError("Insufficient target cells")
    rows = []
    for mode in ep.MODES:
        x = obs[[f"{source}_{mode}_{marker}" for marker in t.MARKERS]].to_numpy()[ok]
        rho = ep.correlation(values, x)
        for i, marker in enumerate(t.MARKERS):
            rows.append(
                [
                    source,
                    roster,
                    hours,
                    required,
                    w.movie,
                    w.well,
                    mode,
                    marker,
                    len(x),
                    len(x) >= 5 and np.ptp(values[:, i]) > 0,
                    rho[i],
                ]
            )
    return rows


def score(folder, lock=LOCK):
    # Ensure that no future observations are read until both windows match.
    pred = check(folder, lock)
    records = []
    for required in (2, 4):
        test = t.prefixes(folder, t.TEST, required)
        for roster in ("history", "registered"):
            targets = t.resolve(folder, test, roster=roster)
            for w, obs in zip(test, targets, strict=True):
                for source in ("history", "registered", "matched"):
                    for hours in sorted({required, 2}):
                        records.extend(
                            field_scores(w, obs, pred, source, roster, hours, required)
                        )
    return pd.DataFrame(
        records, columns=[*KEYS, "movie", "well", "mode", "marker", "n", "valid", "rho"]
    )


def decisions(summary, wells, markers, valid):
    def primary(frame):
        return frame[
            frame.source.eq("history")
            & frame.target.eq("history")
            & frame.hours.eq(2)
            & frame.required.eq(2)
        ]

    scores = primary(summary).set_index("mode").rho
    by_well = primary(wells).pivot(index="well", columns="mode", values="rho")
    by_marker = primary(markers).pivot(index="marker", columns="mode", values="rho")
    if len(by_well) != 2 or len(by_marker) != 3:
        raise ValueError("Expected both wells and all three markers")
    rows = []
    for name, new, old, margin in [
        ("history", "history", "reference", 0.03),
        ("identity", "history", "reassigned", 0.0),
        ("frequency", "history", "two", 0.02),
        ("spatial", "spatial", "history", 0.02),
    ]:
        gain = scores[new] - scores[old]
        well_wins = (by_well[new] > by_well[old]).sum()
        marker_wins = (by_marker[new] > by_marker[old]).sum()
        if name == "identity":
            passed = gain > 0
        else:
            passed = (
                gain >= margin
                and well_wins == 2
                and (name != "history" or marker_wins >= 2)
            )
        result = "pass" if passed else "miss"
        rows.append(
            (
                name,
                new,
                old,
                scores[new],
                scores[old],
                gain,
                well_wins,
                marker_wins,
                result if valid else "inconclusive",
            )
        )
    return pd.DataFrame(
        rows,
        columns=[
            "claim",
            "method",
            "control",
            "rho",
            "reference",
            "gain",
            "well_wins",
            "marker_wins",
            "decision",
        ],
    )


def summarize(fields):
    unit = KEYS + ["mode"]
    shared = fields.groupby([*unit, "well", "marker"], as_index=False).rho.mean()
    wells = shared.groupby([*unit, "well"], as_index=False).rho.mean()
    markers = shared.groupby([*unit, "marker"], as_index=False).rho.mean()
    summary = wells.groupby(unit, as_index=False).rho.mean()
    use = fields[
        fields.source.eq("history")
        & fields.target.eq("history")
        & fields.hours.eq(2)
        & fields.required.eq(2)
    ]
    valid = len(use) == 6 * len(ep.MODES) * len(t.MARKERS) and use.valid.all()
    return {
        "fields": fields,
        "wells": wells,
        "markers": markers,
        "summary": summary,
        "decision": decisions(summary, wells, markers, valid),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=t.DEFAULT)
    p.add_argument("--out", type=Path, default=Path("runs/night/endpoint-score"))
    args = p.parse_args()
    outputs = summarize(score(args.data))
    args.out.mkdir(exist_ok=True, parents=True)
    for key, table in outputs.items():
        table.to_csv(args.out / (key + ".csv"), index=False, float_format="%.8f")
    print(outputs["decision"].to_string(index=False))


if __name__ == "__main__":
    main()
