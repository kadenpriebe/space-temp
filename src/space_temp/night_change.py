"""Predict change between two strictly future intervals on the EPIC reporter split."""

import argparse
import hashlib
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from torch import nn

from . import night_atlas as atlas
from . import night_epic
from . import night_spacing as spacing

MODES = ("current", "summary", "sorted", "scrambled", "focal", "no_signal", "ordered")
SEEDS = (17, 83, 229)
MINIMUM = 10


def future(movie, raw):
    """The two means use no observed frames and do not overlap one another."""
    times = range(movie.cut + 1, movie.cut + 9)
    subset = atlas.window(raw, times.start, times.stop - 1)
    if subset.duplicated(["cell", "time"]).any():
        raise ValueError("Ambiguous future names")
    data = subset.set_index(["cell", "time"])
    keys = pd.MultiIndex.from_product([movie.ids, times])
    continued = keys.isin(data.index).reshape(-1, 8).all(axis=1)
    values = (
        pd.to_numeric(data.blot.reindex(keys), errors="coerce")
        .to_numpy(float)
        .reshape(-1, 8)
    )
    signed = (values - movie.center) / movie.scale
    target = np.column_stack((signed[:, :3].mean(axis=1), signed[:, 5:].mean(axis=1)))
    good = continued & np.isfinite(target).all(axis=1)
    target[~good] = np.nan
    return target


def centered(x):
    return (rankdata(x, axis=0) - 0.5) / len(x) - 0.5


def features(movie, mode):
    if mode not in (*MODES, "reversed") or movie.x.shape[1] != 17:
        raise ValueError("Unknown design or invalid frame count")
    x = movie.x
    if mode == "focal":
        x = x[:, :, : atlas.SELF]
    elif mode == "no_signal":
        x = x[:, :, 2 : atlas.SELF]
    current = x[:, -1]
    if mode == "current":
        return current
    earlier = x[:, :-1]
    parts = [current, earlier.mean(1), earlier.std(1)]
    if mode == "summary":
        return np.column_stack(parts)
    if mode == "sorted":
        earlier = np.sort(earlier, axis=1)
    elif mode == "scrambled":
        seed = int(
            hashlib.sha256(("change/" + movie.name).encode()).hexdigest()[:8], 16
        )
        earlier = earlier[:, np.random.default_rng(seed).permutation(16)]
    elif mode == "reversed":
        earlier = earlier[:, ::-1]
    return np.column_stack(
        [*parts, *(block.mean(1) for block in np.split(earlier, 4, axis=1))]
    )


def source(movies, names, labels, mode):
    rows = []
    for name in names:
        movie = movies[name]
        y = labels[name]
        use = np.isfinite(y).all(axis=1)
        if use.sum() >= MINIMUM:
            rows.append(
                (
                    movie.gene,
                    features(movie, mode)[use],
                    centered(y[use, 1] - y[use, 0]),
                )
            )
    per_gene = Counter(g for g, _, _ in rows)
    w = np.concatenate(
        [
            np.full(len(x), 1 / (len(per_gene) * per_gene[g] * len(x)))
            for g, x, _ in rows
        ]
    )
    return (
        np.concatenate([x for _, x, _ in rows]),
        np.concatenate([y for _, _, y in rows]),
        w,
    )


def neural(x, y, w, q, seed, steps=1600):
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(x.shape[1], 64),
        nn.SiLU(),
        nn.Dropout(0.1),
        nn.Linear(64, 64),
        nn.SiLU(),
        nn.Dropout(0.1),
        nn.Linear(64, 1),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    draws = np.random.default_rng(seed).choice(len(x), size=(steps, 256), p=w)
    a, b, z = [torch.as_tensor(arr, dtype=torch.float32) for arr in (x, y, q)]
    for idx in draws:
        opt.zero_grad(set_to_none=True)
        loss = (model(a[idx]).flatten() - b[idx]).square().mean()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return model(z).flatten().numpy().astype(float)


def predict(x, y, w, q):
    center = w @ x
    sd = np.sqrt(w @ ((x - center) ** 2))
    scale = np.where(sd < 1e-7, 1, sd)
    x = (x - center) / scale
    q = (q - center) / scale
    xt = x.T * w
    gram = xt @ x
    rhs = xt @ y
    line = np.mean(
        [
            q @ np.linalg.solve(gram + penalty * np.eye(x.shape[1]), rhs)
            for penalty in (0.1, 1.0, 10.0)
        ],
        axis=0,
    )
    nets = np.mean([neural(x, y, w, q, seed) for seed in SEEDS], axis=0)
    return (line + nets) / 2


def fingerprints(outputs):
    rows = []
    for name, df in sorted(outputs.items()):
        if not np.isfinite(df.values).all() or not df.index.is_unique:
            raise ValueError("Invalid forecast table")
        content = df.to_csv(float_format="%.7f", index_label="nucleus").encode()
        rows.append(
            [name, len(df), len(df.columns), hashlib.sha256(content).hexdigest()]
        )
    return pd.DataFrame(rows, columns=["movie", "forecasts", "methods", "sha256"])


def freeze(path):
    torch.set_num_threads(1)
    path = night_epic.fetch(path)
    data = spacing.prepare(path)
    train, held = atlas.split(data.roster)
    movies = data.movies
    with zipfile.ZipFile(path) as archive:
        labels = {
            name: future(movies[name], archive.read("CD" + name + ".csv"))
            for name in train
        }
    counted = []
    for name in train:
        y = labels[name]
        n = np.isfinite(y).all(axis=1).sum()
        counted.append([name, movies[name].gene, len(y), n, n >= MINIMUM])
    coverage = pd.DataFrame(
        counted, columns=["movie", "gene", "forecasts", "scored", "included"]
    )
    outputs = {name: pd.DataFrame(index=movies[name].ids) for name in held}
    boundaries = np.cumsum([len(movies[name].ids) for name in held])[:-1]
    for mode in MODES:
        trainset = source(movies, train, labels, mode)
        designs = [mode, "reversed"] if mode == "ordered" else [mode]
        batch = np.concatenate(
            [features(movies[name], key) for key in designs for name in held]
        )
        forecasts = predict(*trainset, batch)
        for key, chunk in zip(designs, np.split(forecasts, len(designs)), strict=True):
            for name, arr in zip(held, np.split(chunk, boundaries), strict=True):
                outputs[name][key] = np.round(arr, 7)
        print("Forecasted", mode, len(trainset[1]), flush=True)
    for name, frame in outputs.items():
        signal = movies[name].signal[:, :-1]
        frame["raw_slope"] = np.round(signal[:, -4:].mean(1) - signal[:, :4].mean(1), 7)
        frame["earlier_level"] = np.round(signal.mean(1), 7)
    return (
        data,
        outputs,
        {"development": coverage, "predictions": fingerprints(outputs)},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=night_epic.DEFAULT)
    p.add_argument("--out", type=Path, default=Path("runs/night/change"))
    args = p.parse_args()
    _, _, tables = freeze(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    for key, table in tables.items():
        table.to_csv(args.out / f"{key}.csv", index=False)
    print(tables["predictions"].forecasts.sum(), "forecasts")


if __name__ == "__main__":
    main()
