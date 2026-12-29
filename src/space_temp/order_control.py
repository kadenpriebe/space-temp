"""Does chronology help with the same 21 frames and a fixed prediction cutoff?"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .sweep_time import CUTOFF, read_tracks
from .temporal.get_tracks import FILES

REPEATS = 999
SEED = 42
# Two channels in the last axis are reporter brightness and nearest-position distance.
TERMS = {"brightness": [0], "spacing": [1], "both": [0, 1]}


def signals(doc, rows):
    """Extract measured prefixes without consulting later positions or target values."""
    scale = np.array([doc["image_resolution"][a + "_um"] for a in "xyz"])
    median = np.nan
    history = np.full((len(rows), CUTOFF + 1, 2), np.nan)
    for frame in doc["positions"]:
        t = frame["time_point"]
        if not 0 <= t <= CUTOFF:
            continue
        meta = frame["position_meta"]
        amounts = {
            tuple(point): total / n
            for point, total, n in zip(
                frame["coords_xyz_px"],
                meta["intensity"],
                meta["intensity_volume"],
                strict=True,
            )
            if total is not None and n and n > 0 and np.isfinite(total / n)
        }
        if len(amounts) < 2:
            raise ValueError("Insufficient observed positions")
        xyz = np.array(list(amounts)) * scale
        if t == CUTOFF:
            median = np.median(list(amounts.values()))
        for i, row in enumerate(rows):
            point = doc["tracks"][row["track"]]["coords_xyz_px"][t]
            distances = np.linalg.norm(xyz - np.array(point) * scale, axis=1)
            history[i, t] = (amounts[tuple(point)], np.partition(distances, 1)[1])
    if not np.isfinite(history).all() or median <= 0:
        raise ValueError("Incomplete observation history")
    history[:, :, 0] /= median
    return history


def load(path):
    rows = read_tracks(path)
    h = signals(json.loads(path.read_bytes()), rows)
    df = pd.DataFrame(rows)
    np.testing.assert_allclose(h[:, -1, 1] - h[:, 0, 1], df.gap_change)
    np.testing.assert_allclose(h[:, :, 0].mean(axis=1), df.dense_mean)
    return df[["movie", "date", "depth_mean", "future"]], h


def scramble(history, movie, rng, keep_start=False):
    """Reorder earlier frames jointly for all positions and both signals per movie."""
    begin = int(keep_start)
    shuffled = history.copy()
    for label in np.unique(movie):
        mask = movie == label
        order = rng.permutation(np.arange(begin, history.shape[1] - 1))
        shuffled[mask, begin:-1] = history[mask][:, order]
    return shuffled


def features(h, depth, keep_start=False):
    earlier = h[:, :-1, :]
    current = h[:, -1, :]
    avg = earlier.mean(axis=1)
    anchor = (current[:, 0] + avg[:, 0]) / 2
    blind = np.column_stack([depth, current, avg, earlier.std(axis=1)])
    # With endpoints fixed, only the slope of the intervening 19 frames is tested.
    first = earlier[:, 0] - avg
    if keep_start:
        blind = np.column_stack([blind, first])
        earlier = earlier[:, 1:]

    t = np.linspace(-1.0, 1.0, earlier.shape[1])
    slope = np.einsum("ntc,t->nc", earlier, t) / (t @ t)
    return anchor, blind, first, slope


def fit(x, residual, movie, train, test):
    """Equal movie-weighted ridge. Fit the standardization and coefficients anew."""
    _, inv, counts = np.unique(movie[train], return_inverse=True, return_counts=True)
    w = 1.0 / counts[inv]
    w /= w.sum()
    center = w @ x[train]
    sd = np.sqrt(w @ ((x[train] - center) ** 2))
    sd[sd < 1e-10] = 1
    z = np.column_stack([np.ones(len(x)), (x - center) / sd])
    a = z[train]
    gram = a.T @ (w[:, None] * a)
    beta = np.linalg.solve(
        gram + 0.5 * np.eye(gram.shape[0]), a.T @ (w * residual[train])
    )
    return z[test] @ beta


def one_panel(df, history, keep_start, repeats):
    movie = df.movie.to_numpy()
    target = df.future.to_numpy()
    depth = df.depth_mean.to_numpy()
    anchor, blind, first, slope = features(history, depth, keep_start)
    residual = target - anchor
    splits = []
    for group in ("movie", "date"):
        labels = df[group].to_numpy()
        for m in np.unique(movie):
            test = movie == m
            train = ~np.isin(labels, labels[test])
            if not train.any():
                raise ValueError("Need independent training recordings")
            splits.append((group, m, train, test))

    def score(x):
        errors = []
        for _, _, train, test in splits:
            correction = fit(x, residual, movie, train, test)
            errors.append(np.abs(residual[test] - correction).mean())
        return np.array(errors)

    def ordered(start, trend):
        return np.stack(
            [
                score(
                    np.column_stack(
                        [blind, trend[:, cols]]
                        if keep_start
                        else [blind, start[:, cols], trend[:, cols]]
                    )
                )
                for cols in TERMS.values()
            ]
        )

    control = score(blind)
    true = ordered(first, slope)
    rng = np.random.default_rng(SEED)
    permutations = []
    for _ in range(repeats):
        _, _, start, trend = features(
            scramble(history, movie, rng, keep_start), depth, keep_start
        )
        permutations.append(ordered(start, trend))
    null = np.stack(permutations)
    summary, folds = [], []
    for group in ("movie", "date"):
        idx = [j for j, (key, *_) in enumerate(splits) if key == group]
        for i, key in enumerate(TERMS):
            mae = true[i, idx].mean()
            shuffled = null[:, i, idx].mean(axis=1)
            summary.append(
                {
                    "holdout": group,
                    "fixed_frames": "first_and_current" if keep_start else "current",
                    "order_terms": key,
                    "blind_mae": control[idx].mean(),
                    "ordered_mae": mae,
                    "shuffled_mean": shuffled.mean(),
                    "shuffled_q05": np.quantile(shuffled, 0.05),
                    "shuffled_q95": np.quantile(shuffled, 0.95),
                    "shuffled_at_or_better": int((shuffled <= mae).sum()),
                    "repeats": repeats,
                }
            )
            for j in idx:
                _, m, train, test = splits[j]
                folds.append(
                    {
                        "holdout": group,
                        "fixed_frames": "first_and_current"
                        if keep_start
                        else "current",
                        "order_terms": key,
                        "movie": m,
                        "train_n": int(train.sum()),
                        "test_n": int(test.sum()),
                        "blind_mae": control[j],
                        "ordered_mae": true[i, j],
                        "shuffled_mean": null[:, i, j].mean(),
                    }
                )
    return pd.DataFrame(summary), pd.DataFrame(folds)


def evaluate(df, history, repeats=REPEATS):
    results = [one_panel(df, history, flag, repeats) for flag in (False, True)]
    return tuple(
        pd.concat(tables, ignore_index=True) for tables in zip(*results, strict=True)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/tracks"))
    parser.add_argument("--out", type=Path, default=Path("runs/search/order"))
    args = parser.parse_args()
    items = [load(args.data / f) for f in FILES]
    df = pd.concat([item[0] for item in items], ignore_index=True)
    summary, folds = evaluate(df, np.concatenate([item[1] for item in items]))
    args.out.mkdir(exist_ok=True, parents=True)
    for name, frame in (("summary", summary), ("folds", folds)):
        frame.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
