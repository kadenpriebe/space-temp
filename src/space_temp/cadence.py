"""Compare 2, 3 and 21 frames on the same four-hour organoid forecast."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .order_control import signals
from .sweep_time import CUTOFF, residual_bank
from .temporal.forecast import extract
from .temporal.get_tracks import FILES

SCHEDULES = ((0, CUTOFF), (0, CUTOFF // 2, CUTOFF), tuple(range(CUTOFF + 1)))
FEATURES = {
    "geometry": ("mean_depth", "change_gap"),
    "matched": (
        "mean_brightness",
        "mean_gap",
        "mean_depth",
        "change_brightness",
        "change_gap",
    ),
    "incremental": (
        "endpoint_depth",
        "change_gap",
        "extra_brightness",
        "extra_gap",
        "extra_depth",
    ),
}


def load(path):
    """Cache independent frame measurements. All feature pooling happens after masking."""
    rows = extract(path)
    doc = json.loads(path.read_bytes())
    measured = signals(doc, rows)
    depth = (
        np.array(
            [
                [
                    pt[2]
                    for pt in doc["tracks"][row["track"]]["coords_xyz_px"][: CUTOFF + 1]
                ]
                for row in rows
            ]
        )
        * doc["image_resolution"]["z_um"]
    )
    metadata = pd.DataFrame(rows)[["movie", "date", "future"]]
    return metadata, np.dstack((measured, depth))


def inputs(history, frames):
    """Only the selected frames can contribute to any predictor."""
    if frames not in SCHEDULES:
        raise ValueError("Unsupported frame schedule")
    seen = history[:, frames, :]
    if not np.all(np.isfinite(seen)):
        raise ValueError("Missing selected observations")
    endpoint = (seen[:, 0] + seen[:, -1]) / 2
    change = seen[:, -1] - seen[:, 0]
    avg = seen.mean(axis=1)
    # A zero vector for the two-frame schedule cannot affect ridge predictions.
    extra = (
        seen[:, 1:-1].mean(axis=1) - endpoint
        if len(frames) > 2
        else np.zeros_like(endpoint)
    )
    return pd.DataFrame(
        {
            "anchor": endpoint[:, 0],
            "mean_brightness": avg[:, 0],
            "mean_gap": avg[:, 1],
            "mean_depth": avg[:, 2],
            "change_brightness": change[:, 0],
            "change_gap": change[:, 1],
            "endpoint_depth": endpoint[:, 2],
            "extra_brightness": extra[:, 0],
            "extra_gap": extra[:, 1],
            "extra_depth": extra[:, 2],
        }
    )


def evaluate(metadata, history):
    folds = []
    for frames in SCHEDULES:
        predictors = inputs(history, frames)
        joined = pd.concat([metadata.reset_index(drop=True), predictors], axis=1)
        for key in ("movie", "date"):
            for movie, test in joined.groupby("movie"):
                train = joined.loc[~joined[key].isin(test[key])]
                if train.empty:
                    raise ValueError("Need independent training movies")
                observed = test.drop(columns="future")
                for family, features in FEATURES.items():
                    estimates = [v for _, v in residual_bank(train, observed, features)]
                    error = np.mean(estimates, axis=0) - test.future.to_numpy()
                    folds.append(
                        {
                            "holdout": key,
                            "movie": movie,
                            "train_n": len(train),
                            "test_n": len(test),
                            "model": family,
                            "frames": len(frames),
                            "mae": np.mean(abs(error)),
                            "rmse": np.mean(error**2) ** 0.5,
                        }
                    )
    folds = pd.DataFrame(folds)
    summary = folds.groupby(["holdout", "model", "frames"], as_index=False)[
        ["mae", "rmse"]
    ].mean()
    return summary, folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/tracks"))
    parser.add_argument("--out", type=Path, default=Path("runs/search/cadence"))
    args = parser.parse_args()
    items = [load(args.data / name) for name in FILES]
    metadata = pd.concat([d for d, _ in items], ignore_index=True)
    summary, folds = evaluate(metadata, np.concatenate([h for _, h in items]))
    args.out.mkdir(exist_ok=True, parents=True)
    for name, frame in (("summary", summary), ("folds", folds)):
        frame.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
