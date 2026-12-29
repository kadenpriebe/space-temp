"""Forecast live reporter brightness with a spatially conditioned recurrent model."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import movie_windows
from .concert_niche import NicheDescriptor

MODES = ("sequence", "cell", "shuffled", "two_frames", "scrambled")
SEEDS = tuple(range(2400, 2408))
STEPS = 420
BATCH = 96


class SpatialHistory(nn.Module):
    def __init__(self):
        super().__init__()
        self.niche = NicheDescriptor(3, out_dim=12, hidden=24, k=movie_windows.K)
        self.gru = nn.GRU(15, 16, batch_first=True)
        self.head = nn.Linear(16, 1)
        nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.head.weight)

    def encode(self, center, average):
        # An affine projection commutes with a normalized weighted mean. Cache
        # neighboring measurements only, and learn both CONCERT layers end to end.
        source = self.niche.proj(center)
        context = self.niche.proj(average)
        return self.niche.pool(torch.cat([source, context], dim=-1))

    def forward(self, x):
        anchor = 0.5 * (x[:, 0, 0] + x[:, -1, 0])
        center, near = x[:, :, :3].clamp(-4, 4), x[:, :, 3:].clamp(-4, 4)
        env = self.encode(center, near)
        _, h = self.gru(torch.cat([center, env], dim=-1))
        return anchor + self.head(h[0]).squeeze(-1)


def visible(x, mode, rng):
    if mode not in MODES:
        raise ValueError("Unknown input mode")
    near = {"cell": 0, "shuffled": 6}.get(mode, 3)
    features = np.concatenate([x[:, :, :3], x[:, :, near : near + 3]], axis=2)
    if mode == "two_frames":
        return features[:, [0, -1]]
    if mode == "scrambled":
        middle = rng.permutation(np.arange(1, features.shape[1] - 1))
        features[:, 1:-1] = features[:, middle]
    return features


def splits(windows):
    """Original movie and date checks plus a separate expanded session test."""
    original = [w for w in windows if w.series == "original"]
    for group, frame, attr in [
        ("movie", original, "movie"),
        ("date", original, "session"),
        ("expanded", windows, "session"),
    ]:
        for held in sorted({getattr(w, attr) for w in frame}):
            train = [w for w in frame if getattr(w, attr) != held]
            test = [w for w in frame if getattr(w, attr) == held and w.begin == 0]
            if {w.movie for w in train} & {w.movie for w in test}:
                raise ValueError("Movie crosses split")
            yield group, held, train, test


def weights(train):
    """Balance sessions, movies within session, windows within movie and cells."""
    sessions = {}
    for w in train:
        m = sessions.setdefault(w.session, {})
        m[w.movie] = m.get(w.movie, 0) + 1
    result = []
    for w in train:
        m = sessions[w.session]
        result.extend([1 / (len(sessions) * len(m) * m[w.movie] * len(w.y))] * len(w.y))
    return np.array(result)


def fit_predict(x, y, p, q, seed, steps=STEPS, batch=BATCH):
    """No evaluation labels, validation curves or early stopping."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    draws = rng.choice(len(x), size=(steps, batch), replace=True, p=p)
    model = SpatialHistory()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
    X, Y, Q = (torch.as_tensor(arr, dtype=torch.float32) for arr in (x, y, q))
    for idx in draws:
        out = model(X[idx])
        loss = nn.functional.smooth_l1_loss(out, Y[idx], beta=0.1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
    model.eval()
    with torch.inference_mode():
        result = model(Q).numpy().astype(float)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite predictions")
    return result


def run_fold(windows, split_index, mode, seeds=SEEDS, steps=STEPS):
    group, held, train, test = list(splits(windows))[split_index]
    p = weights(train)
    rng = np.random.default_rng(1069)
    x = np.concatenate([visible(w.x, mode, rng) for w in train])
    y = np.concatenate([w.y for w in train])
    query = np.concatenate([visible(w.x, mode, rng) for w in test])
    # Freeze all predictions in this fold before any evaluation.
    runs = np.stack([fit_predict(x, y, p, query, seed, steps) for seed in seeds])
    rows = []
    start = 0
    for w in test:
        last = start + len(w.x)
        pred = runs[:, start:last]
        errors = np.abs(pred - w.y).mean(axis=1)
        mae = np.abs(pred.mean(axis=0) - w.y).mean()
        now = w.x[:, -1, 0]
        pair = (w.x[:, 0, 0] + now) / 2
        rows.append(
            dict(
                split=group,
                held=held,
                series=w.series,
                session=w.session,
                movie=w.movie,
                mode=mode,
                n=len(w.y),
                train_movies=len({row.movie for row in train}),
                train_examples=len(x),
                mae=mae,
                persistence=np.abs(now - w.y).mean(),
                two=np.abs(pair - w.y).mean(),
                **{f"seed_{s}": v for s, v in zip(seeds, errors, strict=True)},
            )
        )
        start = last
    return rows


def summarize(folds):
    keys = ["split", "series", "mode"]
    seed_cols = [c for c in folds if c.startswith("seed_")]
    metrics = ["mae", "persistence", "two", *seed_cols]
    df = folds.copy()
    df["unit"] = np.where(df.split.eq("expanded"), df.session, df.movie)
    summary = (
        df.groupby(keys + ["unit"])[metrics].mean().groupby(keys).mean().reset_index()
    )
    summary["seed_sd"] = summary[seed_cols].std(axis=1)
    return summary.drop(columns=seed_cols)


def init(training, data):
    global WINDOWS
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    WINDOWS = movie_windows.load(training, data)


def job(params):
    return run_fold(WINDOWS, *params)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", type=Path, default=Path("data/tracks"))
    p.add_argument("--data", type=Path, default=Path("data/perturbations"))
    p.add_argument("--out", type=Path, default=Path("runs/night/sequence"))
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if args.jobs < 1:
        p.error("Use a positive worker count")
    args.out.mkdir(parents=True, exist_ok=True)
    init(args.training, args.data)
    windows = pd.DataFrame(
        [
            {
                "movie": w.movie,
                "session": w.session,
                "series": w.series,
                "begin": w.begin,
                "forecastable": w.seen,
                "scored": len(w.y),
            }
            for w in WINDOWS
        ]
    )
    windows.to_csv(args.out / "windows.csv", index=False)
    tasks = [(i, mode) for i, _ in enumerate(splits(WINDOWS)) for mode in MODES]
    rows = []
    with ProcessPoolExecutor(
        max_workers=args.jobs, initializer=init, initargs=(args.training, args.data)
    ) as pool:
        for i, result in enumerate(pool.map(job, tasks), start=1):
            rows.extend(result)
            print(
                f"Finished {i} of {len(tasks)} model and split combinations", flush=True
            )
    folds = pd.DataFrame(rows).sort_values(["split", "series", "movie", "mode"])
    summary = summarize(folds)
    folds.to_csv(args.out / "folds.csv", index=False, float_format="%.8f")
    summary.to_csv(args.out / "summary.csv", index=False, float_format="%.8f")
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
