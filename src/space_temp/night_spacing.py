"""Freeze paired reading schedules on the EPIC split before scoring future fluorescence."""

import argparse
import hashlib
import itertools
import zipfile
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import night_atlas as atlas
from . import night_atlas_fit as fit
from . import night_epic

LEADS = (4, 8)
HISTORY = 16
SCHEDULES = {
    "snapshot": (0,),
    "pair1": (0, 1),
    "pair4": (0, 4),
    "pair8": (0, 8),
    "pair16": (0, 16),
    "close": (0, 1, 2, 3, 4),
    "intermediate": (0, 2, 4, 6, 8),
    "wide": (0, 4, 8, 12, 16),
    "recent": (0, 1, 2, 3, 16),
    "early": (0, 13, 14, 15, 16),
    "all": tuple(range(17)),
}
FIVE = tuple(name for name, lags in SCHEDULES.items() if len(lags) == 5)
PERMUTATIONS = tuple(itertools.permutations(range(4)))[1:]
METHODS = (
    "carry",
    *(f"mean_{s}" for s in SCHEDULES if s != "snapshot"),
    *(f"moments_{s}" for s in SCHEDULES),
    *(f"{model}_{s}" for model in ("ordered", "scrambled") for s in FIVE),
)
IDENTITY = ["movie", "nucleus", "gene", "cutoff", "center", "scale", "lead"]


@dataclass
class Outcome:
    y: np.ndarray
    continuous: np.ndarray


@dataclass
class Prepared:
    roster: pd.DataFrame
    movies: dict[str, atlas.Movie]
    labels: dict[str, dict[int, Outcome]]
    history: pd.DataFrame


def extend(movie, prefix):
    """Require the same nuclei through all 17 frames, even for the snapshot."""
    cut = movie.cut
    if not prefix.time.between(cut - HISTORY, cut).all():
        raise ValueError("Unexpected frame in history")
    if prefix.cell.eq("").any() or prefix.duplicated(["time", "cell"]).any():
        raise ValueError("Missing or ambiguous trajectory name")
    if not np.isfinite(prefix[atlas.COLUMNS].to_numpy(float)).all():
        raise ValueError("Nonfinite history")
    frames = [
        prefix[prefix.time.eq(t)].set_index("cell").sort_index()
        for t in range(cut - HISTORY, cut + 1)
    ]
    if any(len(f) <= 12 for f in frames):
        raise ValueError("Insufficient neighborhood context")
    names = set.intersection(*(set(f.index) for f in frames))
    if not names or not names.issubset(set(movie.ids)):
        raise ValueError("Inconsistent or empty eligible population")
    ids = np.array(sorted(names))
    idx = pd.Index(movie.ids).get_indexer(ids)
    # Keep the earlier five-frame inputs exactly. Earlier frames are normalized
    # separately, using the same cutoff median and interquartile range.
    context, brightness = [], []
    for frame in frames[: -(atlas.LOOKBACK + 1)]:
        x, signal = atlas.frame_features(frame, movie.center, movie.scale)
        rows = frame.index.get_indexer(ids)
        context.append(x[rows])
        brightness.append(signal[rows])
    result = replace(
        movie,
        ids=ids,
        x=np.concatenate([np.stack(context, axis=1), movie.x[idx]], axis=1),
        signal=np.concatenate(
            [np.stack(brightness, axis=1), movie.signal[idx]], axis=1
        ),
    )
    return result, len(frames[-1])


def outcomes(movie, raw):
    """Keep signed brightness only for continuous, unambiguous names."""
    future = range(movie.cut + 1, movie.cut + max(LEADS) + 1)
    df = atlas.window(raw, future.start, future.stop - 1)
    if df.duplicated(["cell", "time"]).any():
        raise ValueError("Ambiguous future trajectory")
    idx = pd.MultiIndex.from_product([movie.ids, future])
    data = df.set_index(["cell", "time"])
    present = idx.isin(data.index).reshape(len(movie.ids), -1)
    readings = pd.to_numeric(data.blot.reindex(idx), errors="coerce")
    values = readings.to_numpy(float).reshape(present.shape)
    result = {}
    for lead in LEADS:
        observed = present[:, :lead].all(axis=1)
        y = (values[:, lead - 1] - movie.center) / movie.scale
        result[lead] = Outcome(np.where(observed & np.isfinite(y), y, np.nan), observed)
    return result


def prepare(path):
    """Use the released catalogue. Parse follow-up measurements on development only."""
    table, movies = atlas.load(path)
    if table.to_csv(index=False) != fit.ROSTER.read_text():
        raise ValueError("Changed EPIC roster")
    train, held = atlas.split(table)
    labels, counts = {}, []
    with zipfile.ZipFile(path) as archive:
        for name in train + held:
            m = movies[name]
            raw = archive.read("CD" + name + ".csv")
            prefix = atlas.window(raw, m.cut - HISTORY, m.cut)
            movies[name], n = extend(m, prefix)
            counts.append(
                {
                    "movie": name,
                    "gene": m.gene,
                    "status": "development" if name in train else "held",
                    "cutoff_n": n,
                    "history5": len(m.ids),
                    "history17": len(movies[name].ids),
                }
            )
            if name in train:
                labels[name] = outcomes(movies[name], raw)
    return Prepared(table, movies, labels, pd.DataFrame(counts))


def visible(movie, schedule, shuffled=False):
    """Return selected frame features in time order with current reading last."""
    if schedule not in SCHEDULES or (shuffled and schedule not in FIVE):
        raise ValueError("Unknown schedule or permutation")
    frames = HISTORY - np.array(SCHEDULES[schedule][::-1])
    if shuffled:
        seed = hashlib.sha256(f"spacing1|{movie.name}".encode()).hexdigest()[:8]
        order = PERMUTATIONS[int(seed, 16) % len(PERMUTATIONS)]
        frames[:4] = frames[list(order)]
    return np.concatenate([movie.x[:, frames], movie.signal[:, frames, None]], axis=-1)


def pack(movies, names, schedule, shuffled, lead, labels=None):
    """Give each gene, its available recordings and each retained nucleus equal weight."""
    groups, xx, yy, counts = [], [], [], []
    for name in names:
        movie = movies[name]
        x = visible(movie, schedule, shuffled)
        if labels is not None:
            y = labels[name][lead].y
            ok = np.isfinite(y)
            if not ok.any():
                continue
            yy.append(y[ok])
            x = x[ok]
        xx.append(x)
        groups.append(movie.gene)
        counts.append(len(x))
    if not groups:
        raise ValueError("Empty prediction or training population")
    group_counts = Counter(groups)
    p = np.concatenate(
        [
            np.full(n, 1 / (len(group_counts) * group_counts[g] * n))
            for g, n in zip(groups, counts, strict=True)
        ]
    )
    return fit.Pack(
        np.concatenate(xx), np.concatenate(yy) if yy else None, p, counts, groups
    )


def estimate(train, query, family):
    """Reuse the development-selected architecture, loss, steps and initializations."""
    if query.y is not None or train.y is None or family not in ("ordered", "moments"):
        raise ValueError("Unexpected training or evaluation target")
    values = [
        fit.train_seed(train, query, (family, 64, 0.1), seed, (1600,))[1600]
        for seed in fit.SEEDS
    ]
    return np.mean(values, axis=0)


def forecast(data, lead):
    """Issue every prediction without checking future visibility on test genes."""
    if lead not in LEADS:
        raise ValueError("Unknown lead")
    train, held = atlas.split(data.roster)
    if set(data.labels) != set(train):
        raise ValueError("Unexpected development outcomes")
    rows = []
    for name in held:
        m = data.movies[name]
        rows.extend(
            (name, cell, m.gene, m.cut, m.center, m.scale, lead) for cell in m.ids
        )
    pred = pd.DataFrame(rows, columns=IDENTITY)
    for schedule in SCHEDULES:
        models = (
            ("moments", "ordered", "scrambled") if schedule in FIVE else ("moments",)
        )
        for model in models:
            shuffle = model == "scrambled"
            source = pack(data.movies, train, schedule, shuffle, lead, data.labels)
            query = pack(data.movies, held, schedule, shuffle, lead)
            if model == "moments":
                key = "carry" if schedule == "snapshot" else f"mean_{schedule}"
                pred[key] = query.x[:, :, -1].mean(axis=1)
            family = "ordered" if shuffle else model
            pred[f"{model}_{schedule}"] = estimate(source, query, family)
        print("Forecasted", lead, schedule, len(pred), flush=True)
    return pred[[*IDENTITY, *METHODS]]


def development_counts(data):
    rows = []
    for name, labels in data.labels.items():
        m = data.movies[name]
        for lead in LEADS:
            outcome = labels[lead]
            rows.append(
                (
                    name,
                    m.gene,
                    lead,
                    len(m.ids),
                    outcome.continuous.sum(),
                    np.isfinite(outcome.y).sum(),
                )
            )
    return pd.DataFrame(
        rows, columns=["movie", "gene", "lead", "forecast_n", "continuous", "scored"]
    )


def forecasts(data):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return {lead: forecast(data, lead) for lead in LEADS}


def locks(data, predictions):
    if set(predictions) != set(LEADS):
        raise ValueError("Both forecast horizons are required")
    result = {"history": data.history, "development": development_counts(data)}
    for lead, frame in predictions.items():
        if (
            list(frame.columns) != [*IDENTITY, *METHODS]
            or not frame.lead.eq(lead).all()
        ):
            raise ValueError("Unrecognized forecast format")
        _, held = atlas.split(data.roster)
        expected = [(name, cell) for name in held for cell in data.movies[name].ids]
        if list(zip(frame.movie, frame.nucleus, strict=True)) != expected:
            raise ValueError("Missing or reordered test forecast")
        result[f"lead{lead}"] = fit.fingerprints(frame)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=night_epic.DEFAULT)
    parser.add_argument("--out", type=Path, default=Path("runs/night/spacing"))
    args = parser.parse_args()
    data = prepare(args.data)
    print(data.history.groupby("status")[["cutoff_n", "history5", "history17"]].sum())
    result = locks(data, forecasts(data))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, frame in result.items():
        frame.to_csv(args.out / f"{name}.csv", index=False)
    print("Both forecast horizons locked.")


if __name__ == "__main__":
    main()
