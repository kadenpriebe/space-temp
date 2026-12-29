"""Calibrate another four-hour forecast on the same tissue. No frame 79 labels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .temporal import get_tracks
from .temporal import perturbations as pm

PRACTICE = (20, 30, 39)
NOW = 59
HORIZON = 20
MODELS = (
    "own",
    "other",
    "two",
    "current",
    "current_own",
    "one",
    "full",
    "opposite",
    "latest",
)


def load(training, data):
    docs = {}
    for name in sorted(
        [*get_tracks.FILES, *(k for k in pm.RECORDINGS if k.startswith("rnd"))]
    ):
        first = name in get_tracks.FILES
        body = ((training if first else data) / name).read_bytes()
        (get_tracks.verify if first else pm.verify)(name, body)
        key = Path(name).stem
        prefix = pm.acquisition(key)
        date = key[1:9] if first else ("rnd423" if prefix == "rnd432" else prefix)
        condition = "original" if first else pm.RECORDINGS[name].condition
        doc = json.loads(body)
        if not 11.9 <= doc["image_resolution"]["t_m"] <= 12.1:
            raise ValueError("Check frame spacing")
        docs[key] = (condition, date, doc)
    return docs


def roster(doc, stop):
    """Assemble a new roster at each stop, without requiring earlier eligibility."""
    if stop not in (*PRACTICE, NOW):
        raise ValueError("Unknown cutoff")
    start = stop - HORIZON
    field = pm._signals(doc, [start, stop])
    norm = pm._median(field[stop])
    if field[stop] and norm <= 0:
        raise ValueError("Invalid scaling")
    edges = pm._edges(doc, stop)
    rows = []
    for point, (number, volume) in sorted(field[start].items()):
        path, _ = pm._follow(edges, (start, point), stop)
        if path is None or path[-1] not in field[stop]:
            continue
        total, size = field[stop][path[-1]]
        current = total / size / norm
        rows.append((path[-1], current, (number / volume / norm + current) / 2))
    return pd.DataFrame(rows, columns=["point", "current", "two"]), norm


def outcomes(doc, stop, rows, norm):
    end = stop + HORIZON
    edges = pm._edges(doc, end)
    field = pm._signals(doc, [end])[end]
    labels = []
    for point in rows.point:
        path, reason = pm._follow(edges, (stop, point), end)
        if path is None:
            labels.append((reason, np.nan))
        elif path[-1] not in field:
            labels.append(("missing_target", np.nan))
        else:
            total, size = field[path[-1]]
            labels.append(("ok", total / size / norm))
    return pd.DataFrame(labels, columns=["status", "future"], index=rows.index)


def practice(doc, stop):
    if stop not in PRACTICE or stop + HORIZON > NOW:
        raise ValueError("Practice must end by the forecast cutoff")
    rows, norm = roster(doc, stop)
    y = outcomes(doc, stop, rows, norm).future
    keep = y.notna()
    result = {"stop": stop, "forecasts": len(rows), "retained": keep.sum()}
    for key in ("two", "current"):
        delta = y[keep] - rows.loc[keep, key]
        result[key] = np.median(delta) if keep.any() else np.nan
    return result


def adjustment(table):
    """Include empty windows in the audit, excluding their errors from the mean."""
    avg = (
        table.groupby(["movie", "condition", "date"])[["two", "current"]]
        .mean()
        .fillna(0)
        .reset_index()
    )
    last = table.loc[table.stop == max(PRACTICE)].set_index("movie").two
    avg["latest"] = avg.movie.map(last).fillna(0)
    by_date = avg.groupby(["condition", "date"], as_index=False).two.mean()
    offsets = []
    for row in avg.itertuples():
        other = by_date[
            (by_date.condition == row.condition) & (by_date.date != row.date)
        ]
        offsets.append(other.two.mean() if len(other) else 0.0)
    avg["other"] = offsets
    return avg.set_index("movie")


def predict(rows, shift):
    if "future" in rows or "status" in rows:
        raise ValueError("Remove outcomes before forecasting")
    result = rows.copy()
    result["own"] = result.two + shift.two / 2
    result["other"] = result.two + shift.other / 2
    result["current_own"] = result.current + shift.current / 2
    result["one"] = 1.0
    result["full"] = result.two + shift.two
    result["opposite"] = result.two - shift.two / 2
    result["latest"] = result.two + shift.latest / 2
    return result


def fingerprint(frame, norm):
    """Freeze identities, normalization and predictions without distributing tracks."""
    if not np.isfinite(frame[list(MODELS)].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite forecast")
    h = hashlib.sha256(f"{norm:.12g}\n".encode())
    for r in frame.sort_values("point").itertuples():
        values = [*r.point, *(getattr(r, model) for model in MODELS)]
        h.update((",".join(f"{v:.12g}" for v in values) + "\n").encode())
    return h.hexdigest()


def freeze(docs):
    history = pd.DataFrame(
        [
            dict(movie=m, condition=c, date=d, **practice(doc, t))
            for m, (c, d, doc) in docs.items()
            for t in PRACTICE
        ]
    )
    offsets = adjustment(history)
    forecasts, locks = {}, []
    for m, (condition, date, doc) in docs.items():
        rows, norm = roster(doc, NOW)
        pred = predict(rows, offsets.loc[m])
        forecasts[m] = (pred, norm)
        locks.append(
            {
                "movie": m,
                "condition": condition,
                "date": date,
                "forecasts": len(rows),
                "own_error": offsets.loc[m, "two"],
                "other_error": offsets.loc[m, "other"],
                "sha256": fingerprint(pred, norm),
            }
        )
    return history, pd.DataFrame(locks), forecasts


def check(history, folder):
    original = pd.read_csv(folder / "curvature" / "folds.csv")
    old = original[
        (original.model == "two")
        & (original.split != "date")
        & (original.prefix != "WKS220")
    ]
    current = history[history.stop == 20]
    for key in ["forecasts", "retained"]:
        if (
            not old.set_index("movie")[key]
            .sort_index()
            .equals(current.set_index("movie")[key].sort_index())
        ):
            raise ValueError("Changed practice coverage at frame 20")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", type=Path, default=Path("data/tracks"))
    p.add_argument("--data", type=Path, default=Path("data/perturbations"))
    p.add_argument("--out", type=Path, default=Path("runs/night/return"))
    args = p.parse_args()
    history, locks, _ = freeze(load(args.training, args.data))
    check(history, Path("results/night"))
    args.out.mkdir(parents=True, exist_ok=True)
    for label, frame in [("history", history), ("predictions", locks)]:
        frame.to_csv(args.out / (label + ".csv"), index=False, float_format="%.10f")
    print(locks.groupby("condition").forecasts.agg(["count", "sum"]))


if __name__ == "__main__":
    main()
