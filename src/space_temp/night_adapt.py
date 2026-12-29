"""Use a movie's visible segment for practice before forecasting four hours ahead."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from . import night_curvature as curve
from . import night_reliability as cohort
from . import night_time
from .temporal import get_tracks
from .temporal import perturbations as pm

PRIMARY = "practice"
SEPARATIONS = (4, 7, 10)


def windows(doc):
    """Create short calibration windows bounded by the hour 4 roster and cutoff."""
    observed = cohort.observed(doc)
    if observed is None:
        return None
    table, end, _ = observed
    scale = np.asarray([doc["image_resolution"][f"{k}_um"] for k in "xyz"])
    edges = pm._edges(doc, pm.CUTOFF)
    field = pm._signals(doc, range(pm.CUTOFF + 1))
    tracks = []
    for p in sorted(field[0]):
        path, _ = pm._follow(edges, (0, p), pm.CUTOFF)
        if path is not None and all(pt in field[t] for t, pt in enumerate(path)):
            tracks.append(path)
    if [path[-1] for path in tracks] != end:
        raise ValueError("Disagreement in observed tracking roster")
    xyz = np.asarray(tracks) * scale
    spacing = []
    med = []
    for t, frame in field.items():
        distance = cdist(xyz[:, t, :], np.asarray(list(frame)) * scale)
        if distance.shape[1] < 2:
            raise ValueError("Missing surrounding positions")
        spacing.append(np.partition(distance, 1, axis=1)[:, 1])
        med.append(pm._median(frame))
    pairs = np.array([[field[t][pt] for t, pt in enumerate(path)] for path in tracks])
    signal = pairs[:, :, 0] / pairs[:, :, 1]
    samples = {}
    for lead in SEPARATIONS:
        blocks = []
        for start in range(pm.CUTOFF + 1 - 2 * lead):
            cut = start + lead
            target = cut + lead
            if med[cut] <= 0:
                raise ValueError("Invalid practice scale")
            blocks.append(
                pd.DataFrame(
                    {
                        # Window identity implements equal weights within each local model.
                        "movie": f"practice_{start:02d}",
                        "track": np.arange(len(tracks)),
                        "target_frame": target,
                        "depth_mean": xyz[:, start : cut + 1, 2].mean(axis=1),
                        "gap_change": spacing[cut] - spacing[start],
                        "two": (signal[:, start] + signal[:, cut]) / (2 * med[cut]),
                        "future": signal[:, target] / med[cut],
                    }
                )
            )
        samples[lead] = pd.concat(blocks, ignore_index=True)
    return table.assign(movie="query"), samples


def calibrate(query, samples):
    """The practice response called future is always at or before the real cutoff."""
    if "future" in query or set(samples) != set(SEPARATIONS):
        raise ValueError("Forbidden test outcomes or missing practice set")
    result = {}
    shuffled, omitted = [], []
    for lead, train in samples.items():
        if (train.target_frame > pm.CUTOFF).any():
            raise ValueError("Practice uses later observations")
        predictions = curve.estimates(train, query)
        result[f"lead_{lead}"] = predictions[curve.PRIMARY]
        shuffled.append(predictions["shuffled"])
        peers = query.two.to_numpy().copy()
        if len(query) > 1:
            for i in range(len(query)):
                rest = train[train.track.ne(i)]
                peers[i] = curve.estimates(rest, query.iloc[[i]])[curve.PRIMARY][0]
        omitted.append(peers)
    result["local"] = np.mean(list(result.values()), axis=0)
    result["local_shuffle"] = np.mean(shuffled, axis=0)
    result["local_peers"] = np.mean(omitted, axis=0)
    return result


def load(training, data):
    # Both public releases are checksum-verified by cohort.read.
    frame = cohort.read(training, data)
    frames = []
    for name, subset in frame.groupby("movie"):
        path = (training if name + ".aut" in get_tracks.FILES else data) / (
            name + ".aut"
        )
        query, samples = windows(json.loads(path.read_bytes()))
        keys = [*cohort.GEOMETRY, "two", "persistence"]
        pd.testing.assert_frame_equal(query[keys], subset[keys].reset_index(drop=True))
        frames.append(subset.assign(**calibrate(query, samples)))
        print("Practiced on", name, len(query), flush=True)
    return pd.concat(frames, ignore_index=True)


def mixing(train, query):
    columns = cohort.GEOMETRY
    x = train[columns].to_numpy()
    z = query[columns].to_numpy()
    freq = train.groupby("movie").movie.transform("size").values
    w = 1 / (train.movie.nunique() * freq)
    scale = np.sqrt(w @ ((x - w @ x) ** 2))
    excess = z - np.clip(z, x.min(axis=0), x.max(axis=0))
    distance = np.sum((excess / np.where(scale < 1e-10, 1, scale)) ** 2, axis=1)
    return 1 - 0.75 * np.exp(-distance / 2)


def estimates(train, query):
    raw = curve.estimates(train, query)
    out = {k: raw[k] for k in ["two", "persistence", "two_geometry", curve.PRIMARY]}
    external = out[curve.PRIMARY]
    weight = mixing(train, query)
    for col in ["local", *(f"lead_{lead}" for lead in SEPARATIONS)]:
        out[col] = query[col].values
    for key, local in [
        (PRIMARY, query.local),
        ("shuffled", query.local_shuffle),
        ("peers_only", query.local_peers),
        ("shrink", query.two),
    ]:
        out[key] = (1 - weight) * external + weight * local.values
    out["fixed"] = 0.75 * external + 0.25 * out["local"]
    return out


def decisions(report):
    table = report.pivot(index=["evaluation", "weight"], columns="model", values="mae")
    goal = all(
        table.loc[(s, "movie"), PRIMARY] <= limit
        for s, limit in night_time.LIMITS.items()
    )
    extra = table.loc["ablation_all"]
    if set(extra.index) != {"date", "prefix", "retained"}:
        raise ValueError("Incomplete transfer scores")
    transfer = (
        extra[PRIMARY] < extra[[curve.PRIMARY, "two", "persistence"]].min(axis=1)
    ).all()
    check = table.loc[
        table.index.get_level_values(0).isin(["movie", "date", "ablation_all"])
    ]
    learning = (check[PRIMARY] < check[["shuffled", "shrink"]].min(axis=1)).all()
    return {
        "original": bool(goal),
        "transfer": bool(transfer),
        "learning": bool(learning),
    }


def run(training, data):
    frame = load(training, data)
    mixtures = []

    def record(train, query):
        weight = mixing(train, query)
        mixtures.append(
            {"weight": weight.mean(), "outside": np.count_nonzero(weight > 0.25)}
        )
        return estimates(train, query)

    folds = cohort.folds(frame, record)
    cohort.verify(folds, Path("results/night"), PRIMARY)
    weights = folds.loc[
        folds.model.eq(PRIMARY), ["split", "movie", "forecasts"]
    ].reset_index(drop=True)
    weights = pd.concat([weights, pd.DataFrame(mixtures)], axis=1)
    if weights.isna().any().any():
        raise ValueError("Unaligned weight log")
    summary = cohort.summary(folds)
    flags = pd.DataFrame([decisions(summary)])
    return {"summary": summary, "folds": folds, "mixtures": weights, "decision": flags}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", type=Path, default=Path("data/tracks"))
    p.add_argument("--data", type=Path, default=Path("data/perturbations"))
    p.add_argument("--out", type=Path, default=Path("runs/night/adapt"))
    args = p.parse_args()
    tables = run(args.training, args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    print(
        tables["summary"]
        .pivot(index="model", columns=["evaluation", "weight"], values="mae")
        .round(6)
        .to_string()
    )
    print(tables["decision"])


if __name__ == "__main__":
    main()
