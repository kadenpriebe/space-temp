"""Fit only on the first Teague date. Digest live-to-fixed endpoint predictions."""

import argparse
import hashlib
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from . import night_teague as t

MODES = (
    "appearance",
    "single",
    "reference",
    "two",
    "average",
    "unordered",
    "history",
    "reassigned",
    "spatial",
)
WIDTHS = (0.0, 0.5, 1.5)
PENALTIES = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0)
OPTIONS = list(itertools.product(WIDTHS, PENALTIES))
INPUTS = Path("results/night/teague/prefix.csv")


def rank(x):
    return (
        (rankdata(x, method="average", axis=0) - (len(x) + 1) / 2)
        / len(x)
        * np.sqrt(12.0)
    )


def correlation(y, p):
    """Column-wise rank correlation with an explicit zero for constant forecasts."""
    if len(y) < 2 or not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError("Insufficient or invalid inputs for rank correlation")
    a, b = rank(y), rank(p)
    num = (a * b).sum(0)
    denom = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    return np.divide(num, denom, out=np.zeros_like(num), where=denom > 0)


def features_at_frame(raw, centers):
    """Current six nearest measured neighbors, using only positions in this frame."""
    xy = raw[:, 2:4]
    valid = np.flatnonzero(np.isfinite(xy).all(axis=1))
    if len(valid) < 7 or not np.isfinite(xy[centers]).all():
        raise ValueError("Insufficient spatial context")
    dist, j = cKDTree(xy[valid]).query(xy[centers], k=7)
    # Remove the focal cell explicitly, even when coordinates tie.
    idx = valid[j]
    d = np.where(idx == centers[:, None], np.inf, dist)
    order = np.argsort(d, axis=1, kind="stable")[:, :6]
    gaps = np.take_along_axis(d, order, axis=1)
    neighbors = raw[np.take_along_axis(idx, order, axis=1), 0]
    finite = np.isfinite(neighbors)
    average = np.divide(
        np.where(finite, neighbors, 0.0).sum(1),
        finite.sum(1),
        out=np.full(len(centers), np.nan),
        where=finite.sum(1) > 0,
    )
    return gaps.mean(1), average


def complete(x):
    """Median imputation per visible feature. A wholly missing feature is constant."""
    x = x.copy()
    for j in range(x.shape[1]):
        ok = np.isfinite(x[:, j])
        if not ok.all():
            x[~ok, j] = np.median(x[ok, j]) if ok.any() else 0.0
    return x


def pairing(current):
    order = np.argsort(current, kind="stable")
    if len(order) < 2:
        raise ValueError("Need at least two visible cells")
    result = np.empty(len(order), dtype=int)
    end = len(order) if len(order) % 2 == 0 else len(order) - 3
    result[order[:end:2]] = order[1:end:2]
    result[order[1:end:2]] = order[:end:2]
    if end < len(order):
        result[order[end:]] = np.roll(order[end:], 1)
    return result


def history(x):
    """Separate a symmetric summary from features that distinguish earlier and later."""
    n = x.shape[1]
    t = np.linspace(-1, 1, n)
    level = x.mean(1)
    pooled = np.column_stack([level, x.std(1), x.min(1), x.max(1)])
    contrast = x[:, n // 2 + 1 :].mean(1) - x[:, : n // 2].mean(1)
    return np.column_stack([pooled, x[:, 0], x @ t / (t @ t), contrast])


def encode(w):
    """Rank over all cutoff-eligible cells before consulting any endpoint mask."""
    frames = [
        features_at_frame(raw, w.cell_ids[:, j] - 1)
        for j, raw in enumerate(w.all_cells)
    ]
    gaps, near = (
        complete(np.stack(cols, axis=1)) for cols in zip(*frames, strict=True)
    )
    # Nuclear H2B, shape, depth and image position. No separated SMAD4 intensities.
    shape = [complete(w.x[:, :, j]) for j in (1, 4, 5, 6, 7, 9)]
    current = np.column_stack([w.xy[:, -1, :], *(c[:, -1] for c in shape), gaps[:, -1]])
    movement = np.linalg.norm(np.diff(w.xy, axis=1), axis=2)
    tracking = np.column_stack(
        [
            movement.sum(1),
            np.linalg.norm(w.xy[:, 0] - w.xy[:, -1], axis=1),
            *(
                v
                for c in [*shape, gaps]
                for v in (c.mean(1), c.std(1), c[:, -1] - c[:, 0])
            ),
        ]
    )
    smad = w.smad4
    visible = np.column_stack([smad[:, -1], near[:, -1]])
    base = np.column_stack([current, tracking, visible])
    summary = history(smad)
    swap = smad.copy()
    swap[:, :-1] = smad[pairing(smad[:, -1]), :-1]
    vectors = {
        "appearance": np.column_stack([current, tracking]),
        "single": np.column_stack([current, visible]),
        "reference": base,
        "two": np.column_stack([base, smad[:, 0]]),
        "average": np.column_stack([base, summary[:, 0]]),
        "unordered": np.column_stack([base, summary[:, :4]]),
        "history": np.column_stack([base, summary]),
        "reassigned": np.column_stack([base, history(swap)]),
        "spatial": np.column_stack([base, summary, history(near)]),
    }
    return {name: rank(complete(x)) for name, x in vectors.items()}


def kernel(a, b, width):
    result = a @ b.T / a.shape[1]
    if width:
        result += np.exp(-0.5 * cdist(a, b, "sqeuclidean") / (width**2 * a.shape[1]))
    return result


def learn(examples, query, options):
    """Solve kernel ridge for all requested settings, balancing training fields."""
    x = np.concatenate([e[0] for e in examples])
    y = np.concatenate([rank(e[1]) for e in examples])
    w = np.concatenate(
        [np.full(len(f), 1 / np.sqrt(len(f) * len(examples))) for f, _ in examples]
    )
    answers = {}
    for width in sorted({k for k, _ in options}):
        # Eigendecompose the feature covariance for the small linear system.
        if width == 0:
            z = x / np.sqrt(x.shape[1])
            design = z * w[:, None]
            val, vec = np.linalg.eigh(design.T @ design)
            pred = query / np.sqrt(x.shape[1]) @ vec
            response = vec.T @ design.T @ (w[:, None] * y)
        else:
            gram = kernel(x, x, width)
            kq = kernel(query, x, width)
            val, vec = np.linalg.eigh(gram * w[:, None] * w[None, :])
            pred = (kq * w[None, :]) @ vec
            response = vec.T @ (w[:, None] * y)
        for b, penalty in options:
            if b == width:
                answers[width, penalty] = pred @ (response / (val[:, None] + penalty))
    return answers


def tune(examples):
    if len(examples) != 4:
        raise ValueError("Expected all four training fields")
    validation = []
    for j, (x, y) in enumerate(examples):
        source = examples[:j] + examples[j + 1 :]
        preds = learn(source, x, OPTIONS)
        validation.append([correlation(y, preds[key]) for key in OPTIONS])
    scores = np.mean(validation, axis=0)
    chosen = int(np.argmax(scores.mean(axis=1)))
    return chosen, scores


def verify(windows, prefix):
    for w in windows:
        ref = prefix.loc[(w.movie, (len(w.frames) - 1) // 6)]
        if ref.sha256 != t.fingerprint(w) or int(ref.forecast_n) != len(w.ids):
            raise ValueError("Changed live prefix")


def source(folder, train, roster):
    if any(w.date != t.TRAIN for w in train):
        raise ValueError("Training date only")
    observations = t.resolve(folder, train, roster=roster)
    return [(a.status == "ok", a.y) for a in observations]


def forecast(folder, hours):
    prefix = pd.read_csv(INPUTS).set_index(["movie", "hours"])
    train = t.prefixes(folder, t.TRAIN, hours)
    test = t.prefixes(folder, t.TEST, hours)
    verify([*train, *test], prefix)
    source_x = [encode(w) for w in train]
    query_x = [encode(w) for w in test]
    table = pd.concat(
        [pd.DataFrame({"movie": w.movie, "hours": hours, "cell": w.ids}) for w in test],
        ignore_index=True,
    )
    records = []
    for roster in ("history", "registered"):
        labels = source(folder, train, roster)
        for mode in MODES:
            examples = [
                (x[mode][mask], y[mask])
                for x, (mask, y) in zip(source_x, labels, strict=True)
            ]
            chosen, scores = tune(examples)
            for k, (width, penalty) in enumerate(OPTIONS):
                records.append(
                    [
                        hours,
                        roster,
                        mode,
                        width,
                        penalty,
                        k == chosen,
                        scores[k].mean(),
                        *scores[k],
                    ]
                )
            query = np.concatenate([x[mode] for x in query_x])
            selected = OPTIONS[chosen]
            variants = [(roster, examples)]
            if roster == "history":
                variants.append(("matched", examples[:1]))
            for group, fields in variants:
                values = learn(fields, query, [selected])[selected]
                for j, marker in enumerate(t.MARKERS):
                    table[f"{group}_{mode}_{marker}"] = values[:, j]
    return table, pd.DataFrame(
        records,
        columns=[
            "hours",
            "source",
            "mode",
            "width",
            "penalty",
            "chosen",
            "mean_spearman",
            *t.MARKERS,
        ],
    )


def digest(predictions):
    if predictions.duplicated(["movie", "hours", "cell"]).any():
        raise ValueError("Duplicate cell")
    if not np.isfinite(predictions.drop(columns="movie").to_numpy()).all():
        raise ValueError("Nonfinite prediction")
    result = []
    for (hours, movie), subset in predictions.groupby(["hours", "movie"]):
        text = subset.sort_values("cell").to_csv(
            index=False, float_format="%.8f", lineterminator="\n"
        )
        result.append(
            [hours, movie, len(subset), hashlib.sha256(text.encode()).hexdigest()]
        )
    return pd.DataFrame(result, columns=["hours", "movie", "forecast_n", "sha256"])


def freeze(folder):
    pred, grid = zip(*(forecast(folder, hours) for hours in (2, 4)), strict=True)
    return pd.concat(pred, ignore_index=True), pd.concat(grid, ignore_index=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=t.DEFAULT)
    p.add_argument("--out", type=Path, default=Path("runs/night/endpoint"))
    args = p.parse_args()
    pred, grid = freeze(args.data)
    locks = digest(pred)
    args.out.mkdir(exist_ok=True, parents=True)
    locks.to_csv(args.out / "predictions.csv", index=False)
    grid.to_csv(args.out / "grid.csv", index=False, float_format="%.8f")
    print(locks.groupby("hours").forecast_n.sum().to_string())


if __name__ == "__main__":
    main()
