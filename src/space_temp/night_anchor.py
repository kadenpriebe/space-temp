"""Freeze a fixed five-reading policy and matched dense model at the 100-nucleus stage."""

import argparse
import hashlib
import io
import zipfile
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import night_atlas as atlas
from . import night_atlas_fit as fit
from . import night_epic
from . import night_spacing as spacing

ROSTER_SHA = "460e6b39ba521fcd553718129322fc5a336e9621830a97169b34c834157424b2"
STAGE = 100
PRIMARY = ("anchor", "dense", "snapshot")
LAGS = {
    "anchor": (0, 1, 2, 3, 16),
    "dense": tuple(range(17)),
    "snapshot": (0,),
    "close": (0, 1, 2, 3, 4),
    "wide": (0, 4, 8, 12, 16),
    "recent4": (0, 1, 2, 3),
}
NETWORKS = (*LAGS, "scrambled", "compact", "interpolated")
MEANS = tuple(key for key in LAGS if key != "snapshot")
METHODS = (
    "carry",
    *(f"mean_{name}" for name in MEANS),
    *NETWORKS,
    *(f"cal_{name}" for name in PRIMARY),
)
FORMAT = "%.12g"


def roster():
    """Reuse membership and folds only. Do not import any later staging information."""
    if hashlib.sha256(fit.ROSTER.read_bytes()).hexdigest() != ROSTER_SHA:
        raise ValueError("Unexpected roster")
    return pd.read_csv(
        fit.ROSTER,
        usecols=["movie", "symbol", "status", "fold", "date", "strain", "fusion"],
        dtype={"date": str},
        keep_default_na=False,
    )


def first_stage(raw, stage=STAGE):
    """Index the cell-ordered file by time, then stop reading names at first crossing."""
    records = io.BytesIO(raw)
    if not next(records).startswith(b"cellTime,cell,time,"):
        raise ValueError("Unexpected archive format")
    frames = defaultdict(list)
    for line in records:
        # Time indices locate rows. No measurement or identity is parsed here.
        frames[int(line.split(b",", 3)[2])].append(line)
    for t in sorted(frames):
        names = {line.split(b",", 2)[1] for line in frames[t]}
        names.discard(b"")
        if len(names) >= stage:
            return t
    raise ValueError("Recording never reached the specified stage")


def prefix(raw, name, gene):
    cut = first_stage(raw)
    history = atlas.window(raw, cut - spacing.HISTORY, cut)
    current = atlas.observe(
        history[history.time.ge(cut - atlas.LOOKBACK)], name, gene, cut
    )
    if isinstance(current, str):
        raise TypeError(f"Invalid history in {name} at first crossing: {current}")
    extended, n = spacing.extend(current, history)
    return extended, n, len(current.ids)


def prepare(path):
    table = roster()
    source, held = atlas.split(table)
    info = table.set_index("movie")
    movies, counts, labels = {}, [], {}
    with zipfile.ZipFile(night_epic.fetch(path)) as archive:
        for name in source + held:
            raw = archive.read("CD" + name + ".csv")
            m, n, n5 = prefix(raw, name, info.loc[name, "symbol"])
            movies[name] = m
            counts.append(
                (name, m.gene, info.loc[name, "status"], m.cut, n, n5, len(m.ids))
            )
            if name in source:
                labels[name] = spacing.outcomes(m, raw)
    history = pd.DataFrame(
        counts,
        columns=[
            "movie",
            "gene",
            "status",
            "cutoff",
            "cutoff_n",
            "history5",
            "history17",
        ],
    )
    return spacing.Prepared(table, movies, labels, history)


def slots(model):
    key = "anchor" if model in ("scrambled", "compact", "interpolated") else model
    return 16 - np.array(LAGS[key][::-1])


def select(base, model, scrambled=None):
    """All masked inputs are exact zeros, independent of unscheduled signals."""
    if base.x.shape[1] != 17 or model not in NETWORKS:
        raise ValueError("Unexpected schedule or history length")
    if model == "dense":
        return base
    idx = slots(model)
    selected = base.x[:, idx]
    if model == "compact":
        return replace(base, x=selected)
    x = np.zeros_like(base.x)
    if model == "scrambled":
        if (
            scrambled is None
            or scrambled.shape != selected.shape
            or not np.array_equal(scrambled[:, -1], selected[:, -1])
        ):
            raise ValueError("Wrong current or permuted observations")
        selected = scrambled
    x[:, idx] = selected
    if model == "interpolated":
        # Only the slots between lags 16 and 3 are missing on this schedule.
        for j in range(1, 13):
            x[:, j] = (1 - j / 13) * selected[:, 0] + (j / 13) * selected[:, 1]
    return replace(base, x=x)


def calibrate(y, current, pred, weight):
    """Fit change in signal and a fixed central absolute-error radius out of fold."""
    if (
        not (y.shape == current.shape == pred.shape == weight.shape)
        or not len(weight)
        or np.any(weight <= 0)
        or not np.isfinite([y, current, pred, weight]).all()
    ):
        raise ValueError("Invalid calibration inputs")
    w = weight / weight.sum()
    x, target = pred - current, y - current
    centered = x - w @ x
    var = w @ (centered**2)
    slope = w @ (centered * (target - w @ target)) / var if var > 1e-12 else 0.0
    intercept = w @ (target - slope * x)
    err = abs(y - pred)
    idx = err.argsort(kind="stable")
    radius = err[idx[np.searchsorted(np.cumsum(w[idx]), 0.8)]]
    return {
        "intercept": intercept,
        "slope": slope,
        "radius80": radius,
        "oof_mae": w @ err,
    }


def adjustment(current, estimate, rule):
    return current + rule["intercept"] + rule["slope"] * (estimate - current)


def fit_calibration(data, lead):
    targets, weights, current, groups = [], [], [], []
    preds = {m: [] for m in PRIMARY}
    audit = []
    for fold in range(4):
        train, valid = atlas.split(data.roster, fold)
        tr = spacing.pack(data.movies, train, "all", False, lead, data.labels)
        va = spacing.pack(data.movies, valid, "all", False, lead, data.labels)
        if set(groups) & set(va.genes):
            raise ValueError("Validation gene assigned to multiple folds")
        groups.extend(va.genes)
        targets.append(va.y)
        current.append(va.x[:, -1, -1])
        weights.append(va.weight * len(set(va.genes)))
        audit.append(
            {
                "lead": lead,
                "fold": fold,
                "train_genes": len(set(tr.genes)),
                "train_movies": len(tr.counts),
                "train_n": len(tr.x),
                "valid_genes": len(set(va.genes)),
                "valid_movies": len(va.counts),
                "valid_n": len(va.x),
            }
        )
        masked = replace(va, y=None)
        for name in PRIMARY:
            estimate = spacing.estimate(
                select(tr, name), select(masked, name), "ordered"
            )
            preds[name].append(estimate)
        print("Calibrating", lead, "fold", fold, flush=True)
    y, base, w = map(np.concatenate, (targets, current, weights))
    return (
        {name: calibrate(y, base, np.concatenate(p), w) for name, p in preds.items()},
        audit,
    )


def forecast(data, lead, rules):
    """Freeze estimates before any information on test-track retention."""
    if lead not in spacing.LEADS or set(rules) != set(PRIMARY):
        raise ValueError("Unknown lead or calibration")
    train, held = atlas.split(data.roster)
    if set(data.labels) != set(train):
        raise ValueError("Training labels required exclusively for development")
    tr = spacing.pack(data.movies, train, "all", False, lead, data.labels)
    q = spacing.pack(data.movies, held, "all", False, lead)
    # Same deterministic permutation for every nucleus in each recording.
    tr_perm = spacing.pack(data.movies, train, "recent", True, lead, data.labels)
    q_perm = spacing.pack(data.movies, held, "recent", True, lead)
    rows = []
    for name in held:
        m = data.movies[name]
        rows.extend(
            (name, cell, m.gene, m.cut, m.center, m.scale, lead) for cell in m.ids
        )
    pred = pd.DataFrame(rows, columns=spacing.IDENTITY)
    pred["carry"] = q.x[:, -1, -1]
    for name in MEANS:
        pred[f"mean_{name}"] = q.x[:, slots(name), -1].mean(axis=1)
    for name in NETWORKS:
        estimate = spacing.estimate(
            select(tr, name, tr_perm.x), select(q, name, q_perm.x), "ordered"
        )
        pred[name] = estimate
        if name in PRIMARY:
            pred[f"cal_{name}"] = adjustment(
                pred["carry"].to_numpy(), estimate, rules[name]
            )
        print("Forecasted", lead, name, len(pred), flush=True)
    return pred[[*spacing.IDENTITY, *METHODS]]


def locks(data, predictions, calibration, folds):
    if set(predictions) != set(spacing.LEADS):
        raise ValueError("Need both forecast horizons")
    table = {
        "history": data.history,
        "development": spacing.development_counts(data),
        "calibration": calibration,
        "folds": folds,
    }
    _, held = atlas.split(data.roster)
    expected = [(name, cell) for name in held for cell in data.movies[name].ids]
    for lead, df in predictions.items():
        if (
            list(df.columns) != [*spacing.IDENTITY, *METHODS]
            or not df.lead.eq(lead).all()
            or list(zip(df.movie, df.nucleus, strict=True)) != expected
        ):
            raise ValueError("Missing or reordered forecasts")
        table[f"lead{lead}"] = fit.fingerprints(df)
    return table


def run(data):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train, _ = atlas.split(data.roster)
    if set(data.labels) != set(train):
        raise ValueError("Unexpected outcome in training data")
    predictions, calibration, audit = {}, [], []
    for lead in spacing.LEADS:
        rules, folds = fit_calibration(data, lead)
        calibration.extend({"lead": lead, "method": k, **v} for k, v in rules.items())
        audit.extend(folds)
        predictions[lead] = forecast(data, lead, rules)
    table = locks(data, predictions, pd.DataFrame(calibration), pd.DataFrame(audit))
    return predictions, table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=night_epic.DEFAULT)
    p.add_argument("--out", type=Path, default=Path("runs/night/anchor"))
    args = p.parse_args()
    data = prepare(args.data)
    print(data.history.groupby("status")[["cutoff_n", "history5", "history17"]].sum())
    _, tables = run(data)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(args.out / f"{name}.csv", index=False, float_format=FORMAT)
    print("Forecast fingerprints and calibration frozen.")


if __name__ == "__main__":
    main()
