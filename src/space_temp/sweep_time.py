"""Explore four-hour forecasts with a fixed cohort, scale and prediction cutoff."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import trim_mean

from .temporal.forecast import FRAMES, HISTORY, RECENT, extract, ridge
from .temporal.get_tracks import FILES

CUTOFF = FRAMES[-2]
PENALTIES = (0.25, 0.5, 1.0)
# Fit an adjustment to the mean of the first and last observed readings.
FEATURES = {
    "signal": ("anchor", "change"),
    "depth": ("depth_mean",),
    "spacing": ("gap_change",),
    "geometry": ("depth_mean", "gap_change"),
    "geometry_pair": ("depth_pair", "gap_change"),
    "geometry_three": ("depth_three", "gap_change"),
    "geometry_current": ("depth", "gap_change"),
    "geometry_neighbors": ("depth_mean", "gap_change", "neighbor"),
    "geometry_signal": ("depth_mean", "gap_change", "anchor", "change"),
    "size": ("depth_mean", "size_mean", "size_change"),
    "geometry_size": ("depth_mean", "gap_change", "size_mean", "size_change"),
    "local_context": ("depth_mean", "neighbor", "distance"),
}
# The adaptive comparison includes controls that do not learn from labels.
SELECT = ("average", "anchor", "dense_mean", "dense_median") + tuple(FEATURES)


def prefix(doc, rows):
    """Derive additional predictors from observed positions and track prefixes only."""
    resolution = doc["image_resolution"]
    scale = np.array([resolution[a + "_um"] for a in "xyz"])
    frames = {}
    for p in doc["positions"]:
        t = p["time_point"]
        if t < 0 or t > CUTOFF:
            continue
        meta = p["position_meta"]
        readings = {}
        for pt, v, n in zip(
            p["coords_xyz_px"], meta["intensity"], meta["intensity_volume"], strict=True
        ):
            if v is None or not n or n <= 0 or not np.isfinite(v / n):
                continue
            if tuple(pt) in readings:
                raise ValueError("Duplicate position")
            readings[tuple(pt)] = (v / n, n)
        if not readings or (t in (0, CUTOFF) and len(readings) < 2):
            raise ValueError("Insufficient positions to derive four-hour features")
        xyz = np.array(list(readings)) * scale
        frames[t] = (xyz, readings, np.median([n for _, n in readings.values()]))
    if set(frames) != set(range(CUTOFF + 1)):
        raise ValueError("Missing frames before the cutoff")
    median = np.median([v for v, _ in frames[CUTOFF][1].values()])
    if median <= 0:
        raise ValueError("Invalid four-hour measurement prefix")

    def gap(t, point):
        distances = np.linalg.norm(frames[t][0] - point, axis=1)
        # One distance is zero for this cell. All observed positions are eligible.
        return np.partition(distances, 1)[1]

    for row in rows:
        pts = doc["tracks"][row["track"]]["coords_xyz_px"][: CUTOFF + 1]
        xyz = np.array(pts) * scale
        values, sizes = [], []
        for t, pt in enumerate(pts):
            _, measurements, size_median = frames[t]
            if tuple(pt) not in measurements:
                raise ValueError("Missing prefix observation, cannot change the cohort")
            signal, size = measurements[tuple(pt)]
            values.append(signal / median)
            sizes.append(size / size_median)
        if not np.allclose(
            [values[0], values[10], values[-1]], [row["start"], row["mid"], row["now"]]
        ):
            raise ValueError("Cohort or brightness normalization changed")
        row.update(
            anchor=(values[0] + values[-1]) / 2,
            change=values[-1] - values[0],
            dense_mean=np.mean(values),
            dense_median=np.median(values),
            dense_trim=trim_mean(values, 0.2),
            depth_mean=xyz[:, 2].mean(),
            depth_pair=xyz[[0, CUTOFF], 2].mean(),
            depth_three=xyz[[0, 10, CUTOFF], 2].mean(),
            gap_change=gap(CUTOFF, xyz[-1]) - gap(0, xyz[0]),
            size_mean=np.mean(sizes),
            size_change=sizes[-1] - sizes[0],
        )
    return rows


def read_tracks(path):
    # Use the verified files and the original complete-track cohort.
    rows = extract(path)
    return prefix(json.loads(path.read_bytes()), rows)


def residual_bank(train, observed, features):
    """Ridge on ordinary and log residuals, equal total weight per movie."""
    x = train[list(features)].to_numpy()
    w = 1 / train.groupby("movie").movie.transform("size").to_numpy()
    w /= w.sum()
    mu = w @ x
    sd = np.sqrt(w @ ((x - mu) ** 2))
    sd[sd < 1e-10] = 1
    a = np.column_stack([np.ones(len(x)), (x - mu) / sd])
    z = (observed[list(features)].to_numpy() - mu) / sd
    b = np.column_stack([np.ones(len(observed)), z])
    origin = train.anchor.to_numpy()
    target = train.future.to_numpy()
    anchor = observed.anchor.to_numpy()
    if np.any(target <= 0) or np.any(anchor <= 0) or np.any(origin <= 0):
        raise ValueError("Log correction needs positive brightness")
    rhs = a.T @ (w[:, None] * np.c_[target - origin, np.log(target / origin)])
    gram = a.T @ (w[:, None] * a)
    for penalty in PENALTIES:
        delta, ratio = (b @ np.linalg.solve(gram + penalty * np.eye(len(gram)), rhs)).T
        yield f"add_{penalty:g}", anchor + delta
        yield f"log_{penalty:g}", anchor * np.exp(ratio)


def predict(train, observed, individual=True):
    """Predict from features only. No held-out targets are passed to this function."""
    if "future" in observed or set(train.movie) & set(observed.movie):
        raise ValueError("Test labels must be removed and movies must be disjoint")
    now = observed.now.to_numpy()
    preds = {
        "persistence": now,
        "average": observed[HISTORY].to_numpy().mean(1),
        "recent_average": observed[RECENT].to_numpy().mean(1),
        "reversion": (now + 1) / 2,
        "anchor": observed.anchor.to_numpy(),
        "dense_mean": observed.dense_mean.to_numpy(),
        "dense_median": observed.dense_median.to_numpy(),
        "dense_trim": observed.dense_trim.to_numpy(),
    }
    if individual:
        for name, names in {
            "history": HISTORY,
            "both": HISTORY + ["neighbor"],
            "original_geometry": HISTORY + ["distance", "depth"],
            "recent": RECENT,
            "current": ["now"],
        }.items():
            preds[name] = ridge(train, observed, names)
    for family, features in FEATURES.items():
        variants = dict(residual_bank(train, observed, features))
        preds[family] = np.mean(list(variants.values()), axis=0)
        if individual:
            for kind, values in variants.items():
                preds[f"{family}_{kind}"] = values
    if individual:
        # Reverse only the test-time change in spacing. This is a diagnostic,
        # deliberately excluded from model selection and ensemble averages.
        swapped = observed.assign(gap_change=-observed.gap_change)
        bank = residual_bank(train, swapped, FEATURES["geometry"])
        preds["geometry_reverse_gap"] = np.mean([v for _, v in bank], axis=0)
    return preds


def rank_candidates(train):
    """Rank model families using leave-one-training-movie-out MAE only."""
    if train.movie.nunique() < 2:
        return ["anchor"]
    losses = []
    for movie, val in train.groupby("movie"):
        inner = train.loc[train.movie != movie]
        preds = predict(inner, val.drop(columns="future"), individual=False)
        losses.append(
            [np.abs(preds[name] - val.future.to_numpy()).mean() for name in SELECT]
        )
    return [SELECT[i] for i in np.argsort(np.mean(losses, axis=0), kind="stable")]


def sweep(df):
    rows = []
    for group in ("movie", "date"):
        for movie, test in df.groupby("movie"):
            train = df.loc[~df[group].isin(test[group])]
            if train.empty:
                raise ValueError(f"No training movies outside {group}")
            ranking = rank_candidates(train)
            preds = predict(train, test.drop(columns="future"))
            picked = {}
            for k in (1, 2, 4, 8):
                name = f"nested_top{k}"
                picked[name] = "|".join(ranking[:k])
                preds[name] = np.mean([preds[c] for c in ranking[:k]], axis=0)
            preds["all_mean"] = np.mean([preds[c] for c in SELECT], axis=0)
            target = test.future.to_numpy()
            now = test.now.to_numpy()
            for name, prediction in preds.items():
                error = prediction - target
                rising, falling = target > now, target < now
                bal = np.nan
                if name != "persistence" and rising.any() and falling.any():
                    bal = (
                        (prediction[rising] > now[rising]).mean()
                        + (prediction[falling] < now[falling]).mean()
                    ) / 2
                rows.append(
                    {
                        "holdout": group,
                        "movie": movie,
                        "train_n": len(train),
                        "test_n": len(test),
                        "model": name,
                        "selected": picked.get(name, ""),
                        "mae": np.abs(error).mean(),
                        "rmse": np.sqrt(np.mean(error**2)),
                        "balanced_accuracy": bal,
                    }
                )
    folds = pd.DataFrame(rows)
    summary = folds.groupby(["holdout", "model"], as_index=False)[
        ["mae", "rmse", "balanced_accuracy"]
    ].mean()
    return folds, summary.sort_values(["holdout", "mae"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/tracks"))
    parser.add_argument("--out", type=Path, default=Path("runs/search/time"))
    args = parser.parse_args()
    df = pd.DataFrame([row for name in FILES for row in read_tracks(args.data / name)])
    folds, summary = sweep(df)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, table in (("folds", folds), ("summary", summary)):
        table.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    print(
        summary[
            summary.model.isin(
                SELECT + ("nested_top1", "nested_top4", "all_mean", "persistence")
            )
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
