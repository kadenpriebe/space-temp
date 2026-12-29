"""Learn which nuclei to revisit using only other reporters for supervision."""

import argparse
import hashlib
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from torch import nn

from . import night_atlas as atlas
from . import night_epic

CANDIDATES = ("learned", "bright", "contrast", "coverage")
BUDGETS = (5, 10, 25, 50, 100)
SEEDS = (1327, 1987, 2111)
POLICY_SEEDS = (2477, 2557, 3253, 3271, 4447)
ROSTER = atlas.CATALOG.parent / "roster.csv"


@dataclass
class Field:
    movie: str
    gene: str
    cut: int
    center: float
    scale: float
    ids: np.ndarray
    x: np.ndarray
    start: np.ndarray


def snapshot(prefix, name, gene, cut):
    if not prefix.time.eq(cut).all() or prefix.cell.duplicated().any():
        raise ValueError("Expected one snapshot with distinct names")
    df = prefix.set_index("cell").sort_index()
    low, center, high = np.percentile(df.blot, [25, 50, 75])
    if high <= low:
        raise ValueError("No initial interquartile range")
    x, start = atlas.frame_features(df, center, high - low)
    if not np.isfinite(x).all():
        raise ValueError("Invalid features")
    return Field(name, gene, cut, center, high - low, df.index.to_numpy(), x, start)


def reading(m, raw, lead):
    """Return a reading only for a name observed continuously through the lead."""
    times = range(m.cut + 1, m.cut + lead + 1)
    frame = atlas.window(raw, times.start, times.stop - 1)
    if frame.duplicated(["cell", "time"]).any():
        raise ValueError("Ambiguous track")
    idx = pd.MultiIndex.from_product([m.ids, times])
    table = frame.set_index(["cell", "time"])
    linked = idx.isin(table.index).reshape(-1, lead).all(axis=1)
    values = pd.to_numeric(table.blot.reindex(idx), errors="coerce").to_numpy(float)
    value = (values.reshape(-1, lead)[:, -1] - m.center) / m.scale
    return np.where(linked & np.isfinite(value), value, np.nan)


def prepare(path):
    roster = pd.read_csv(ROSTER, dtype={"date": str}, keep_default_na=False)
    dev, held = atlas.split(roster)
    movies, repeat, y = {}, {}, {}
    with zipfile.ZipFile(night_epic.fetch(path)) as archive:
        for row in roster.itertuples():
            if row.movie not in dev and row.movie not in held:
                continue
            raw = archive.read("CD" + row.movie + ".csv")
            cut = atlas.cutoff(raw)
            if cut != row.cutoff:
                raise ValueError("Stage differs from catalogue")
            m = snapshot(atlas.window(raw, cut, cut), row.movie, row.symbol, cut)
            movies[row.movie] = m
            if row.movie in dev:
                repeat[row.movie] = reading(m, raw, 2)
                y[row.movie] = reading(m, raw, 4)
    return roster, movies, repeat, y


def update_inputs(x, observed):
    """No statistic uses any other purchased follow-up signal."""
    new = np.arcsinh(observed)
    return np.column_stack([x, new, new - x[:, 0]])


def weights(groups, counts):
    per = Counter(groups)
    return np.concatenate(
        [
            np.full(n, 1.0 / len(per) / per[g] / n)
            for g, n in zip(groups, counts, strict=True)
        ]
    )


def inputs(names, movies, values, repeats=None, policy=False):
    groups, counts, x, y = [], [], [], []
    for name in names:
        m = movies[name]
        target = values[name]
        ok = np.isfinite(target)
        if repeats is not None:
            ok &= np.isfinite(repeats[name])
        if not ok.any():
            continue
        counts.append(ok.sum())
        groups.append(m.gene)
        xx = m.x[ok]
        offset = 0 if policy else m.start[ok]
        if repeats is not None:
            offset = repeats[name][ok]
            xx = update_inputs(xx, offset)
        x.append(xx)
        y.append(target[ok] - offset)
    return np.vstack(x), np.concatenate(y), weights(groups, counts)


def train(x, y, w, policy=False):
    seeds = POLICY_SEEDS if policy else SEEDS
    steps, width = (500, 32) if policy else (800, 64)
    X = torch.as_tensor(x, dtype=torch.float32)
    Y = torch.as_tensor(y, dtype=torch.float32)
    models = []
    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        network = nn.Sequential(
            nn.Linear(X.shape[1], width),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )
        nn.init.zeros_(network[-1].weight)
        nn.init.zeros_(network[-1].bias)
        opt = torch.optim.AdamW(network.parameters(), lr=0.002, weight_decay=0.02)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
        for idx in rng.choice(len(x), size=(steps, 192), p=w):
            opt.zero_grad(set_to_none=True)
            pred = network(X[idx]).squeeze(1)
            if policy:
                loss = nn.functional.mse_loss(pred, Y[idx])
            else:
                loss = nn.functional.smooth_l1_loss(pred, Y[idx], beta=0.1)
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
        models.append(network.eval())
    return models


def predict(models, x):
    with torch.inference_mode():
        xx = torch.as_tensor(x, dtype=torch.float32)
        return np.mean([net(xx)[:, 0].numpy().astype(float) for net in models], axis=0)


def update(models, baseline, x, observed):
    ok = np.isfinite(observed)
    pred = baseline.copy()
    if ok.any():
        features = update_inputs(x[ok], observed[ok])
        pred[ok] = observed[ok] + predict(models, features)
    return pred


def reward(baseline, updated, actual):
    """Average over all starting cells equals gain among scored cells."""
    ok = np.isfinite(actual)
    if not ok.any():
        return np.full_like(actual, np.nan)
    gain = np.abs(actual - baseline) - np.abs(actual - updated)
    return np.where(ok, gain / ok.mean(), 0.0)


def priorities(m, benefit):
    """Return one complete ordering per policy. No future mask is accepted."""
    order = {
        "learned": np.argsort(-benefit, kind="stable"),
        "bright": np.argsort(-m.start, kind="stable"),
        "contrast": np.argsort(-np.abs(m.x[:, 0] - m.x[:, atlas.SELF]), kind="stable"),
    }
    xyz = m.x[:, 2:5]
    distance = cdist(xyz, xyz)
    next_index = int(np.argmin(np.linalg.norm(xyz, axis=1)))
    selected = []
    near = np.full(len(xyz), np.inf)
    for _ in range(len(xyz)):
        selected.append(next_index)
        near = np.minimum(near, distance[next_index])
        near[next_index] = -np.inf
        next_index = int(np.argmax(near))
    order["coverage"] = np.array(selected)
    return order


def benefits(data):
    roster, movies, repeat, y = data
    dev, _ = atlas.split(roster)
    if set(repeat) != set(dev) or set(y) != set(dev):
        raise ValueError("Development outcome boundary violated")
    values = {}
    rows = []
    for fold in range(4):
        source, valid = atlas.split(roster, fold)
        first = train(*inputs(source, movies, y))
        second = train(*inputs(source, movies, y, repeat))
        for name in valid:
            m = movies[name]
            base = m.start + predict(first, m.x)
            refreshed = update(second, base, m.x, repeat[name])
            values[name] = reward(base, refreshed, y[name])
            rows.append(
                (
                    name,
                    m.gene,
                    fold,
                    len(m.ids),
                    np.isfinite(repeat[name]).sum(),
                    np.isfinite(y[name]).sum(),
                    values[name].mean(),
                )
            )
    return values, pd.DataFrame(
        rows,
        columns=[
            "movie",
            "gene",
            "fold",
            "start_n",
            "repeat_n",
            "scored",
            "mean_benefit",
        ],
    )


def fingerprint(m, base, order, models):
    """Bind identities, input features, first forecasts, ranking and update weights."""
    digest = hashlib.sha256()
    digest.update(f"{m.movie}|{m.gene}|{m.cut}|{m.center:.8f}|{m.scale:.8f}\n".encode())
    for network in models:
        for p in network.parameters():
            digest.update(p.detach().numpy().astype("<f4").tobytes())
    for i, name in enumerate(m.ids):
        digest.update(f"{name},{base[i]:.7f},".encode())
        digest.update((",".join(f"{v:.7f}" for v in m.x[i]) + "\n").encode())
    for key in CANDIDATES:
        picked = order[key]
        if not np.array_equal(np.sort(picked), np.arange(len(m.ids))):
            raise ValueError("Invalid measurement order")
        digest.update(key.encode())
        digest.update(np.asarray(picked, dtype="<i4").tobytes())
    return digest.hexdigest()


def freeze(data):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    table, movies, repeat, y = data
    values, dev = benefits(data)
    source, held = atlas.split(table)
    policy = train(*inputs(source, movies, values, policy=True), policy=True)
    first = train(*inputs(source, movies, y))
    second = train(*inputs(source, movies, y, repeat))
    decisions = {}
    locks = []
    for name in held:
        m = movies[name]
        base = m.start + predict(first, m.x)
        order = priorities(m, predict(policy, m.x))
        decisions[name] = (m, base, order)
        locks.append((name, m.gene, len(m.ids), fingerprint(m, base, order, second)))
    return (
        dev,
        pd.DataFrame(locks, columns=["movie", "gene", "start_n", "sha256"]),
        decisions,
        second,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=night_epic.DEFAULT)
    p.add_argument("--out", type=Path, default=Path("runs/night/revisit"))
    args = p.parse_args()
    dev, locks, _, _ = freeze(prepare(args.data))
    args.out.mkdir(parents=True, exist_ok=True)
    dev.to_csv(args.out / "development.csv", index=False, float_format="%.8f")
    locks.to_csv(args.out / "decisions.csv", index=False)
    print(f"Locked {locks.start_n.sum()} decisions across {len(locks)} recordings")


if __name__ == "__main__":
    main()
