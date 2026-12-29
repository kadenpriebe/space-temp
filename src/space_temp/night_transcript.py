"""Freeze RNA forecasts from the first 17 readings of a matched signaling trace."""

import argparse
import csv
import gzip
import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.stats import rankdata

URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE94nnn/GSE94383/suppl/"
FILES = {
    "cell_ids": "6a72e8175da12438aa011d930887e9e0e944814d8d7cd6ffb7fe8ba85a8ccecd",
    "single_cell_dynamics": "7798f9e4d73c87c198acaaab3838afdd16a4838a093dc22da8a4f3ae1e59e27d",
    "fpms": "91c3269ccb4e36f85719bbfa206b31ea4fe2e1c11017035b31bc39d3915332df",
}
PENALTIES = (0.01, 0.1, 1.0)
WIDTH = 17
SPLIT = {
    "development": (150, {1: 92, 2: 37, 3: 45, 4: 23}),
    "primary": (150, {5: 44, 6: 63, 8: 48, 10: 16}),
    "later": (300, {9: 59, 10: 9}),
}


def fetch(data: Path, key: str):
    def verify(path):
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != FILES[key]:
                raise ValueError(f"Check the release of {path.name}")

    name = f"GSE94383_{key}.csv.gz"
    path = data / name
    data.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=data) as temp:
            tmp = Path(temp) / name
            with (
                urllib.request.urlopen(URL + name, timeout=240) as src,
                tmp.open("xb") as dst,
            ):
                shutil.copyfileobj(src, dst)
            verify(tmp)
            try:
                path.hardlink_to(tmp)
            except FileExistsError:
                pass
    verify(path)
    return path


def visible(x):
    """Recompute the visible scale. Later columns cannot enter the output."""
    if x.ndim != 2 or x.shape[1] < WIDTH or not np.isfinite(x[:, :WIDTH]).all():
        raise ValueError("Incomplete prefix")
    prefix = np.asarray(x[:, :WIDTH], dtype=float)
    span = np.ptp(prefix, axis=1, keepdims=True)
    return np.round(
        (prefix - prefix.min(axis=1, keepdims=True)) / np.where(span, span, 1), 6
    )


def matched(meta, trace, rna_names):
    if not (
        meta.index.is_unique and trace.index.is_unique and pd.Index(rna_names).is_unique
    ):
        raise ValueError("Repeated cell ID")
    if set(trace.index) != set(rna_names) or not trace.index.isin(meta.index).all():
        raise ValueError("Mismatched measurement IDs")
    labels = meta.loc[trace.index].copy()
    labels["prefix"] = labels.index.str.split("-").str[0].astype(int)
    sizes = labels["Time point"].map({0: 1, 75: 17, 150: 32, 300: 62})
    expected = np.arange(trace.shape[1]) < sizes.to_numpy()[:, None]
    if not np.array_equal(expected, np.isfinite(trace.values)):
        raise ValueError("Unrecognized time or gap in trace")
    return labels.sort_index()


def load(data):
    meta = pd.read_csv(fetch(data, "cell_ids"), comment="#", index_col=0)
    trace = pd.read_csv(fetch(data, "single_cell_dynamics"), index_col=0)
    path = fetch(data, "fpms")
    with gzip.open(path, "rt") as f:
        names = next(csv.reader(f))[1:]
    if list(trace.columns) != list(map(str, range(62))) or trace.shape[0] != 823:
        raise ValueError("Unexpected trace layout")
    if len(meta) != 839 or set(meta.index) - set(trace.index) != {
        f"9-{i}" for i in range(68, 84)
    }:
        raise ValueError("Unexpected unmatched metadata")
    labels = matched(meta, trace, names)
    roster = {}
    for split, (minutes, counts) in SPLIT.items():
        subset = labels.loc[
            labels.Condition.eq("Stim")
            & labels["Time point"].eq(minutes)
            & labels.prefix.isin(counts)
        ]
        if subset.prefix.value_counts().to_dict() != counts:
            raise ValueError(f"Unexpected group counts for {split}")
        roster[split] = subset.prefix
    groups = pd.concat(roster, names=["split", "cell"])
    if not groups.index.get_level_values("cell").is_unique:
        raise ValueError("Overlapping cells")
    features = pd.DataFrame(
        visible(trace.loc[groups.index.get_level_values("cell")].values),
        index=groups.index.get_level_values("cell"),
    )
    return groups, features, path


def expression(path, cells):
    """Project the CSV to the requested columns. Order by cell ID, never position."""
    take = set(cells)
    values = pd.read_csv(
        path,
        usecols=lambda c: c == "Unnamed: 0" or c in take,
        index_col=0,
        keep_default_na=False,
    )
    if (
        set(values.columns) != take
        or len(take) != len(cells)
        or not values.index.is_unique
    ):
        raise ValueError("Missing cell or repeated expression label")
    result = values.loc[:, list(cells)].T.astype(float)
    if not np.isfinite(result.values).all() or (result.values < 0).any():
        raise ValueError("Invalid expression estimate")
    return result


def rank(x):
    """Column ranks with zero mean and unit RMS. Constants stay at zero."""
    centered = rankdata(x, axis=0) - (len(x) + 1) / 2
    scale = np.sqrt(np.mean(centered**2, axis=0))
    return centered / np.where(scale, scale, 1)


def spearman(y, predicted):
    return (rank(y) * rank(predicted)).mean(axis=0)


def eligible(train, groups):
    detection = (train > 0).mean(axis=0)
    variation = (train.groupby(groups).nunique() > 1).all(axis=0)
    return detection[variation & detection.ge(0.2)].sort_index()


def balanced(groups):
    _, position, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return 1 / (len(counts) * counts[position])


def design(x, name):
    current = x[:, -1:]
    if name == "current":
        return current
    if name == "two":
        return x[:, [0, -1]]
    if name == "sparse":
        return x[:, ::4]
    if name == "summary":
        return np.column_stack(
            (current, x.mean(1), x.std(1), x[:, :8].mean(1), x[:, 9:].mean(1))
        )
    if name == "sorted":
        return np.column_stack((current, np.sort(x[:, :-1], axis=1)))
    if name == "ordered":
        return x
    raise ValueError(name)


def swap(x):
    """Transfer earlier values among close current values in one technical group."""
    if len(x) < 2:
        raise ValueError("Need peers for reassignment")
    idx = np.argsort(x[:, -1], kind="stable")
    n = len(x) if len(x) % 2 == 0 else len(x) - 3
    out = x.copy()
    out[idx[:n], :-1] = x[idx[:n].reshape(-1, 2)[:, ::-1].ravel(), :-1]
    if n < len(x):
        out[idx[n:], :-1] = x[np.roll(idx[n:], 1), :-1]
    return out


def kernel(x, z):
    dot = x @ z.T / x.shape[1]
    d2 = (x**2).mean(1)[:, None] + (z**2).mean(1)[None, :] - 2 * dot
    return dot + np.exp(-0.5 * np.maximum(0, d2))


def predict(train, target, group, test, name):
    weights = balanced(group)
    x = design(train, name)
    z = design(test, name)
    center = weights @ x
    scale = np.sqrt(weights @ ((x - center) ** 2))
    scale[scale < 1e-10] = 1
    x = (x - center) / scale
    z = (z - center) / scale
    gram, cross = kernel(x, x), kernel(z, x)
    # Weighted empirical mean loss plus lambda times the squared RKHS norm.
    factors = [
        solve(gram + np.diag(p / weights), cross.T, assume_a="pos").T for p in PENALTIES
    ]
    return np.mean(factors, axis=0) @ target


def responses(train, groups):
    target = np.empty_like(train, dtype=float)
    for g in np.unique(groups):
        mask = groups == g
        target[mask] = rank(train[mask])
    return target


def select(train, groups, x, n=100):
    freq = eligible(train, groups)
    if len(freq) < n:
        raise ValueError("Too few eligible genes")
    groups = groups.to_numpy()
    label = train.loc[:, freq.index].to_numpy()
    y = responses(label, groups)
    stats = freq.rename("detection").to_frame()
    for method in ("current", "ordered"):
        scores = []
        for g in np.unique(groups):
            q = groups == g
            predicted = predict(x[~q], y[~q], groups[~q], x[q], method)
            scores.append(spearman(label[q], predicted))
        stats[method] = np.mean(scores, axis=0)
    stats["average"] = (stats.current + stats.ordered) / 2
    for panel, key in [("selected", "average"), ("frequent", "detection")]:
        # Rows are already sorted by gene, giving a deterministic tie break.
        stats[panel] = stats[key].rank(method="first", ascending=False).le(n)
    return stats, y


def digest(names, values=None):
    h = hashlib.sha256(("\n".join(names) + "\n").encode())
    if values is not None:
        h.update(np.rint(values * 1e6).astype("<i8").tobytes())
    return h.hexdigest()


def freeze(data):
    groups, features, path = load(data)
    dev = groups["development"]
    train = expression(path, dev.index)
    if train.shape[1] != 21383:
        raise ValueError("Check RNA features")
    x = features.loc[dev.index].to_numpy()
    stats, target = select(train, dev, x)
    locks = []
    predictions = {}
    for split in ["primary", "later"]:
        for prefix, part in groups[split].groupby(groups[split]):
            z = features.loc[part.index].to_numpy()
            for method in (
                "current",
                "two",
                "sparse",
                "summary",
                "sorted",
                "ordered",
                "reassigned",
            ):
                if method == "reassigned":
                    query, fit = swap(z), "ordered"
                else:
                    query, fit = z, method
                yhat = predict(x, target, dev.values, query, fit)
                # Evaluate exactly the forecast precision that was frozen.
                yhat = np.round(yhat, 6)
                predictions[split, prefix, method] = yhat
                locks.append(
                    [
                        split,
                        prefix,
                        method,
                        len(z),
                        len(stats),
                        digest(stats.index),
                        digest(part.index, yhat),
                    ]
                )
    locked = pd.DataFrame(
        locks,
        columns=[
            "split",
            "prefix",
            "method",
            "cells",
            "genes",
            "genes_sha256",
            "forecast_sha256",
        ],
    )
    panels = (
        stats.loc[stats.selected | stats.frequent].rename_axis("gene").reset_index()
    )
    return groups, path, stats, predictions, {"panels": panels, "forecasts": locked}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/gse94383"))
    p.add_argument("--out", type=Path, default=Path("runs/night/transcript"))
    args = p.parse_args()
    groups, _, stats, _, frames = freeze(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    for key, df in frames.items():
        df.to_csv(args.out / f"{key}.csv", index=False, float_format="%.9f")
    print(groups.groupby(level=0).size())
    print(
        "Eligible", len(stats), "Shared", int((stats.selected & stats.frequent).sum())
    )
    print(stats.groupby("selected")[["current", "ordered", "average"]].mean())


if __name__ == "__main__":
    main()
