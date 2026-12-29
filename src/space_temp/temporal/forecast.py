"""Forecast hour 8 Axin2 reporter brightness in held-out intestinal organoid recordings."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .get_tracks import FILES, verify

FRAMES = (0, 10, 18, 19, 20, 40)
HISTORY = ["now", "mid", "start"]
RECENT = ["now", "recent2", "recent1"]
MODELS = {
    "current": ["now"],
    "recent": RECENT,
    "history": HISTORY,
    "spatial": ["now", "neighbor"],
    "both": HISTORY + ["neighbor"],
    "geometry": HISTORY + ["distance", "depth"],
    "geometry_plus": HISTORY + ["distance", "depth", "neighbor"],
}


def extract(path):
    """Read verified tracks, using only the cutoff frame for scaling and neighbors."""
    content = path.read_bytes()
    verify(path.name, content)
    doc = json.loads(content)
    res = doc["image_resolution"]
    if res["t_m"] != 12:
        raise ValueError("Expected 12 minutes between frames")
    scale = np.array([res[key] for key in ("x_um", "y_um", "z_um")])
    frames = {}
    for frame in doc["positions"]:
        t = frame["time_point"]
        if t not in FRAMES:
            continue
        meta = frame["position_meta"]
        measured = {}
        for pt, total, volume in zip(
            frame["coords_xyz_px"],
            meta["intensity"],
            meta["intensity_volume"],
            strict=True,
        ):
            if (
                total is None
                or not volume
                or volume <= 0
                or not np.isfinite(total / volume)
            ):
                continue
            if tuple(pt) in measured:
                raise ValueError(f"Duplicate position in frame {t}")
            measured[tuple(pt)] = total / volume
        frames[t] = measured

    if set(frames) != set(FRAMES) or len(frames[20]) < 6:
        raise ValueError("Missing frames or too few neighbors")
    current = frames[20]
    coords = np.array(list(current)) * scale
    brightness = np.array(list(current.values()))
    reference = np.median(brightness)
    if reference <= 0:
        raise ValueError("Nonpositive cutoff median")
    values = brightness / reference

    rows = []
    for idx, track in enumerate(doc["tracks"]):
        points = track["coords_xyz_px"]
        if track["time_point_start"] != 0 or len(points) <= 40:
            continue
        if any(tuple(points[t]) not in m for t, m in frames.items()):
            continue
        signal = {t: m[tuple(points[t])] / reference for t, m in frames.items()}
        distances = np.linalg.norm(coords - np.array(points[20]) * scale, axis=1)
        # The point itself is the unique nearest match.
        near = np.argsort(distances, kind="stable")[1:6]
        rows.append(
            {
                "movie": path.stem,
                "date": path.stem[1:9],
                "track": idx,
                "start": signal[0],
                "mid": signal[10],
                "recent1": signal[18],
                "recent2": signal[19],
                "now": signal[20],
                "future": signal[40],
                "neighbor": values[near].mean(),
                "distance": distances[near].mean(),
                "depth": points[20][2] * scale[2],
            }
        )
    print(
        path.stem, len(rows), "eligible tracks among", len(current), "measured at 4 h"
    )
    return rows


def ridge(train, test, features):
    """Fixed penalty of 1, training-only scaling, equal total weight per movie."""
    x = train[features].to_numpy()
    target = train.future.to_numpy()
    w = 1 / train.groupby("movie").movie.transform("size").to_numpy()
    w /= w.mean()
    center = np.average(x, axis=0, weights=w)
    sd = np.sqrt(np.average((x - center) ** 2, axis=0, weights=w))
    sd[sd < 1e-10] = 1
    z = (x - center) / sd
    mu = np.average(target, weights=w)
    beta = np.linalg.solve(
        z.T @ (w[:, None] * z) + np.eye(len(features)), z.T @ (w * (target - mu))
    )
    return mu + ((test[features].to_numpy() - center) / sd) @ beta


def evaluate(df, group):
    """Score each test movie while excluding all movies sharing the holdout key."""
    rows = []
    for movie, test in df.groupby("movie", sort=False):
        train = df[~df[group].isin(test[group])]
        if train.empty:
            raise ValueError(f"No training records outside held-out {group}")
        now = test.now.to_numpy()
        future = test.future.to_numpy()
        preds = {"persistence": now, "median": np.ones(len(test))}
        for name, features in MODELS.items():
            preds[name] = ridge(train, test, features)
        preds["average"] = test[HISTORY].mean(axis=1).to_numpy()
        preds["recent_average"] = test[RECENT].mean(axis=1).to_numpy()
        preds["reversion"] = now * 0.5 + 0.5
        rising, falling = future > now, future < now
        for name, pred in preds.items():
            hits = balanced = None
            if name != "persistence":
                up, down = pred[rising] > now[rising], pred[falling] < now[falling]
                hits = int(up.sum() + down.sum())
                if up.size and down.size:
                    balanced = (up.mean() + down.mean()) / 2
            rows.append(
                {
                    "holdout": group,
                    "movie": movie,
                    "train_n": len(train),
                    "test_n": len(test),
                    "model": name,
                    "rising": rising.sum(),
                    "falling": falling.sum(),
                    "sign_correct": hits,
                    "balanced_accuracy": balanced,
                    "mae": np.abs(pred - future).mean(),
                    "rmse": np.sqrt(np.mean((pred - future) ** 2)),
                }
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/tracks"))
    parser.add_argument("--out", type=Path, default=Path("runs/temporal.csv"))
    args = parser.parse_args()
    df = pd.DataFrame([row for name in FILES for row in extract(args.data / name)])
    results = pd.concat(
        [evaluate(df, key) for key in ("movie", "date")], ignore_index=True
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    results.to_csv(args.out, index=False, float_format="%.8f")
    print("MAE with equal weight per movie")
    print(
        results.groupby(["model", "holdout"]).mae.mean().unstack().round(5).to_string()
    )


if __name__ == "__main__":
    main()
