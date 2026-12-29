"""Select forecasting models on development reporters and freeze held-out predictions."""

import argparse
import hashlib
import itertools
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from . import night_atlas as atlas
from . import night_epic

MODES = ("snapshot", "spatial", "two", "cell", "scrambled")
NETS = ("ordered", "gru", "moments", "filter")
CONFIGS = tuple(itertools.product(NETS, (32, 64), (0.1, 1.0)))
STEPS = (100, 300, 800, 1600)
SEEDS = (1103, 2213, 4423)
PENALTIES = (0.0001, 0.001, 0.01, 0.1)
BATCH = 192
ROSTER = atlas.CATALOG.parent / "roster.csv"
KEYS = ["mode", "family", "width", "parameter", "steps"]


def target(movie, raw):
    """Use a continuous exact name. Never splice a daughter onto a parent."""
    times = range(movie.cut + 1, movie.cut + atlas.HORIZON + 1)
    df = atlas.window(raw, times.start, times.stop - 1)
    if df.duplicated(["cell", "time"]).any():
        raise ValueError("Ambiguous future name")
    index = pd.MultiIndex.from_product([movie.ids, times])
    data = df.set_index(["cell", "time"])
    observed = index.isin(data.index).reshape(len(movie.ids), -1).all(axis=1)
    end = pd.to_numeric(data.blot.reindex(index), errors="coerce").to_numpy(float)
    y = (end.reshape(len(movie.ids), -1)[:, -1] - movie.center) / movie.scale
    return np.where(observed & np.isfinite(y), y, np.nan)


def development(archive, roster, movies):
    train, held = atlas.split(roster)
    if set(train) & set(held):
        raise ValueError("Held-out record in development")
    labels = {}
    for name in train:
        raw = archive.read("CD" + name + ".csv")
        labels[name] = target(movies[name], raw)
    return labels


def prepare(path):
    table, movies = atlas.load(path)
    if table.to_csv(index=False) != ROSTER.read_text():
        raise ValueError("The EPIC split has changed")
    with zipfile.ZipFile(path) as archive:
        labels = development(archive, table, movies)
    return table, movies, labels


def visible(m, mode):
    if mode not in MODES:
        raise ValueError("Unknown measurement arm")
    order = np.arange(5)
    if mode == "snapshot":
        order = order[-1:]
    elif mode == "two":
        order = order[[0, -1]]
    elif mode == "scrambled":
        options = list(itertools.permutations([1, 2, 3]))[1:]
        seed = int(hashlib.sha256(m.name.encode()).hexdigest()[:8], 16)
        order[1:-1] = options[seed % len(options)]
    x = m.x[:, order, : atlas.SELF if mode == "cell" else None]
    # First feature is asinh-brightness. The extra channel is the uncompressed
    # reading, for the residual connection and the normalized filter only.
    return np.concatenate([x, m.signal[:, order, None]], axis=-1)


@dataclass
class Pack:
    x: np.ndarray
    y: np.ndarray | None
    weight: np.ndarray
    counts: list
    genes: list

    def evaluate(self, pred):
        if self.y is None or pred.shape != self.y.shape:
            raise ValueError("Requires matched development targets")
        if not np.isfinite(pred).all():
            raise ValueError("Invalid forecast")
        return np.abs(pred - self.y) @ self.weight


def pack(movies, names, mode, labels=None):
    groups, xx, yy, counts = [], [], [], []
    for name in names:
        m = movies[name]
        features = visible(m, mode)
        if labels is not None:
            y = labels[name]
            ok = np.isfinite(y)
            if not ok.any():
                continue
            yy.append(y[ok])
            features = features[ok]
        xx.append(features)
        groups.append(m.gene)
        counts.append(len(features))
    if not groups:
        raise ValueError("Empty split")
    per_gene = Counter(groups)
    p = np.concatenate(
        [
            np.full(n, 1 / (len(per_gene) * per_gene[g] * n))
            for g, n in zip(groups, counts, strict=True)
        ]
    )
    return Pack(
        np.concatenate(xx), np.concatenate(yy) if yy else None, p, counts, groups
    )


def linear(train, q, penalty):
    """Standardize only on training frames. Fit the change from current signal."""
    x = train.x[:, :, :-1].reshape(len(train.x), -1)
    query = q.x[:, :, :-1].reshape(len(q.x), -1)
    mean = train.weight @ x
    sd = np.sqrt(np.maximum(1e-8, train.weight @ ((x - mean) ** 2)))
    x = (x - mean) / sd
    query = (query - mean) / sd
    y = train.y - train.x[:, -1, -1]
    intercept = train.weight @ y
    design = x.T * train.weight
    beta = np.linalg.solve(
        design @ x + np.eye(x.shape[1]) * penalty, design @ (y - intercept)
    )
    return q.x[:, -1, -1] + intercept + query @ beta


class Forecast(nn.Module):
    """Predict a correction to either the last value or a learned convex average."""

    def __init__(self, family, shape, width):
        super().__init__()
        self.family = family
        steps, features = shape
        f = features - 1
        if family == "gru":
            self.encoder = nn.GRU(f, width, batch_first=True)
        elif family == "filter":
            self.encoder = nn.Sequential(
                nn.Linear(f * 2, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
            )
            self.attention = nn.Linear(width, 1)
        else:
            self.encoder = nn.Sequential(
                nn.Linear(f * (steps if family == "ordered" else 3), width),
                nn.SiLU(),
                nn.Linear(width, width),
                nn.SiLU(),
            )
        self.head = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(width, width // 2),
            nn.SiLU(),
            nn.Linear(width // 2, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        features = x[:, :, :-1]
        base = x[:, -1, -1]
        if self.family == "ordered":
            h = self.encoder(features.flatten(1))
        elif self.family == "moments":
            h = self.encoder(
                torch.cat(
                    [features[:, -1], features.mean(1), features.std(1, correction=0)],
                    1,
                )
            )
        elif self.family == "filter":
            current = features[:, [-1]].expand_as(features)
            per_frame = self.encoder(torch.cat([current, features], 2))
            w = self.attention(per_frame).softmax(1)
            base = (w.squeeze(-1) * x[:, :, -1]).sum(1)
            h = (w * per_frame).sum(1)
        elif self.family == "gru":
            _, state = self.encoder(features)
            h = state[-1]
        else:
            raise ValueError("Unknown architecture")
        return base + self.head(h).squeeze(-1)


def train_seed(train, query, config, seed, steps=STEPS):
    family, width, beta = config
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Forecast(family, train.x.shape[1:], width)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, STEPS[-1], eta_min=0.00015
    )
    x, y, q = [
        torch.as_tensor(arr, dtype=torch.float32) for arr in (train.x, train.y, query.x)
    ]
    draws = rng.choice(len(x), size=(max(steps), BATCH), p=train.weight)
    outputs = {}
    for i, idx in enumerate(draws, start=1):
        opt.zero_grad(set_to_none=True)
        loss = F.smooth_l1_loss(net(x[idx]), y[idx], beta=beta)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if i in steps:
            net.eval()
            with torch.inference_mode():
                outputs[i] = net(q).numpy().astype(float)
            net.train()
    return outputs


def baselines(train, q, mode):
    yield ("carry", 0, 0.0, 0), q.x[:, -1, -1]
    if mode != "snapshot":
        yield ("average", 0, 0.0, 0), q.x[:, [0, -1], -1].mean(axis=1)
    for penalty in PENALTIES:
        yield ("ridge", 0, penalty, 0), linear(train, q, penalty)


def init(data):
    global DATA
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    DATA = data


def evaluate(job):
    fold, mode, conf = job
    table, movies, labels = DATA
    train, valid = atlas.split(table, fold)
    tr = pack(movies, train, mode, labels)
    q = pack(movies, valid, mode, labels)
    rows = []

    def record(key, pred, seed_values=None):
        row = dict(zip(KEYS, (mode, *key), strict=True))
        row.update(
            fold=fold,
            train_n=len(tr.x),
            valid_n=len(q.x),
            genes=len(set(q.genes)),
            movies=len(q.counts),
            mae=q.evaluate(pred),
        )
        if seed_values is not None:
            row.update(
                {
                    f"seed_{seed}": q.evaluate(p)
                    for seed, p in zip(SEEDS, seed_values, strict=True)
                }
            )
        rows.append(row)

    if conf is None:
        for key, pred in baselines(tr, q, mode):
            record(key, pred)
    else:
        fits = [train_seed(tr, q, conf, s) for s in SEEDS]
        for step in STEPS:
            preds = np.stack([fit[step] for fit in fits])
            record((*conf, step), preds.mean(0), preds)
    return rows


def sweep(data, workers, out):
    jobs = list(itertools.product(range(4), MODES, (None, *CONFIGS)))
    rows = []
    with ProcessPoolExecutor(
        max_workers=workers, initializer=init, initargs=(data,)
    ) as pool:
        for i, chunk in enumerate(pool.map(evaluate, jobs), start=1):
            rows.extend(chunk)
            if i % 5 == 0 or i == len(jobs):
                print(f"Validation tasks {i}/{len(jobs)}", flush=True)
                pd.DataFrame(rows).to_csv(
                    out / "grid.partial", index=False, float_format="%.12g"
                )
    (out / "grid.partial").replace(out / "grid.csv")
    return pd.read_csv(out / "grid.csv")


def candidates(mode):
    yield ("carry", 0, 0.0, 0)
    if mode != "snapshot":
        yield ("average", 0, 0.0, 0)
    for p in PENALTIES:
        yield ("ridge", 0, p, 0)
    for config in CONFIGS:
        for step in STEPS:
            yield (*config, step)


def choices(grid, data):
    """Verify every fold and tie breaker before averaging scores over genes."""
    table, movies, labels = data
    records = {}
    for fold in range(4):
        source, query = atlas.split(table, fold)
        tr = pack(movies, source, "snapshot", labels)
        q = pack(movies, query, "snapshot", labels)
        records[fold] = (len(tr.x), len(q.x), len(set(q.genes)), len(q.counts))
    full = [(m, *k) for m in MODES for k in candidates(m)]
    expected = set(full)
    if len(grid) != 4 * len(full) or grid.duplicated(KEYS + ["fold"]).any():
        raise ValueError("Invalid validation grid length or duplicate candidate")
    for row in grid.itertuples():
        if (row.mode, row.family, row.width, row.parameter, row.steps) not in expected:
            raise ValueError("Unexpected candidate in grid")
        if records.get(row.fold) != (row.train_n, row.valid_n, row.genes, row.movies):
            raise ValueError("Mismatched development counts")
    if not np.isfinite(grid.mae).all() or (grid.mae < 0).any():
        raise ValueError("Invalid development scores")
    grouped = grid.sort_values("fold", kind="stable").groupby(KEYS, sort=False)
    ranks = []
    for key in full:
        df = grouped.get_group(key)
        row = dict(zip(KEYS, key, strict=True))
        row["mae"] = np.average(df.mae, weights=df.genes)
        ranks.append(row)
    table = pd.DataFrame(ranks)
    # Stable order from the fixed enumeration resolves identical validation scores.
    ordered = table.sort_values("mae", kind="stable")
    records = []
    for mode in MODES:
        arm = ordered[ordered["mode"] == mode]
        for variant, opt in [
            ("selected", arm),
            ("linear", arm[arm.family.eq("ridge")]),
            ("neural", arm[arm.family.isin(NETS)]),
        ]:
            records.append({"variant": variant, **opt.iloc[0].to_dict()})
    return table, pd.DataFrame(records)


def final(data, selected):
    table, movies, labels = data
    train, held = atlas.split(table)
    if set(labels) != set(train):
        raise ValueError("Unexpected training outcome")
    idx = pd.DataFrame(
        [
            (
                name,
                cell,
                movies[name].gene,
                movies[name].cut,
                movies[name].center,
                movies[name].scale,
            )
            for name in held
            for cell in movies[name].ids
        ],
        columns=["movie", "nucleus", "gene", "cutoff", "center", "scale"],
    )
    for mode in MODES:
        tr = pack(movies, train, mode, labels)
        q = pack(movies, held, mode)
        predictions = dict(baselines(tr, q, mode))
        if mode == "spatial":
            idx["carry"] = predictions["carry", 0, 0.0, 0]
            idx["average"] = predictions["average", 0, 0.0, 0]
            idx["mean5"] = q.x[:, :, -1].mean(axis=1)
        for row in selected[selected["mode"].eq(mode)].itertuples():
            conf = (row.family, row.width, row.parameter)
            key = (*conf, row.steps)
            if key not in predictions:
                values = [
                    train_seed(tr, q, conf, s, (row.steps,))[row.steps] for s in SEEDS
                ]
                predictions[key] = np.mean(values, axis=0)
            col = mode if row.variant == "selected" else f"{mode}_{row.variant}"
            if col in idx:
                raise ValueError("Forecast column name collision")
            idx[col] = predictions[key]
    return idx


def fingerprints(pred):
    signals = pred.drop(columns=["movie", "nucleus", "gene"])
    if (
        pred.duplicated(["movie", "nucleus"]).any()
        or not np.isfinite(signals).all().all()
    ):
        raise ValueError("Ambiguous or nonfinite forecasts")
    rows = []
    for movie, group in pred.groupby("movie"):
        text = group.sort_values("nucleus").to_csv(
            index=False, float_format="%.7f", lineterminator="\n"
        )
        rows.append((movie, len(group), hashlib.sha256(text.encode()).hexdigest()))
    return pd.DataFrame(rows, columns=["movie", "forecast_n", "sha256"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=night_epic.DEFAULT)
    p.add_argument("--out", type=Path, default=Path("runs/night/atlas"))
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument(
        "--grid", type=Path, help="Optional, reuse the completed development grid"
    )
    args = p.parse_args()
    if args.jobs < 1:
        p.error("Use at least one worker")
    args.out.mkdir(parents=True, exist_ok=True)
    data = prepare(args.data)
    init(data)
    names, _, labels = data
    tally = names[names.status.eq("development")][
        ["movie", "symbol", "fold", "forecast_n"]
    ].copy()
    tally["scored"] = [int(np.isfinite(labels[n]).sum()) for n in tally.movie]
    tally.to_csv(args.out / "development.csv", index=False)
    print(
        f"Observed {tally.scored.sum()} development targets in {(tally.scored > 0).sum()} movies",
        flush=True,
    )
    grid = pd.read_csv(args.grid) if args.grid else sweep(data, args.jobs, args.out)
    ranks, selection = choices(grid, data)
    ranks.to_csv(args.out / "rank.csv", index=False, float_format="%.12g")
    selection.to_csv(args.out / "selection.csv", index=False, float_format="%.12g")
    print(selection.to_string(index=False), flush=True)
    pred = final(data, selection)
    fps = fingerprints(pred)
    fps.to_csv(args.out / "predictions.csv", index=False)
    print(f"Locked {len(pred)} forecasts in {len(fps)} recordings", flush=True)


if __name__ == "__main__":
    main()
