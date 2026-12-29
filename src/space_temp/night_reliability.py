"""Test whether nearby brightness readings improve a fixed geometry forecast."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_time
from .temporal import get_tracks
from .temporal import perturbations as pm

PRIMARY = "reliable_geometry"
NEAR = ((0, 1, 2), (20, 19, 18))
MIDDLE = ((0, 8, 9), (20, 12, 11))
GEOMETRY = ["depth_mean", "gap_change"]
ARMS = {
    "near": (False, False, NEAR),
    "shift": (True, False, NEAR),
    "volume": (False, True, NEAR),
    "reliable": (True, True, NEAR),
    "middle": (True, True, MIDDLE),
}


def confidence(volume):
    """Discount deviations from the track's typical frame-relative volume."""
    if not np.isfinite(volume).all() or np.any(volume <= 0):
        raise ValueError("Expected positive finite sampled volumes")
    relative = volume / np.median(volume, axis=0)
    ratio = relative / np.median(relative, axis=1, keepdims=True)
    return np.minimum(ratio, 1 / ratio)


def estimate(signal, quality, shift, volume, triples):
    """Average two endpoint estimates. All eligible cutoff tracks enter the offsets."""
    endpoints = []
    for e, j, k in triples:
        cols = [e, j, k]
        x = signal[:, cols]
        if shift:
            x = x + np.median(signal[:, [e]] - x, axis=0)
        weights = np.array([3.0, 2.0, 1.0])
        if volume:
            weights = weights * quality[:, cols]
        endpoints.append(np.average(x, axis=1, weights=weights))
    return np.mean(endpoints, axis=0)


def observed(doc):
    """Construct all candidates and geometry using only frames through the cutoff."""
    res = doc["image_resolution"]
    if not 11.9 <= res["t_m"] <= 12.1:
        raise ValueError("Incompatible frame spacing")
    scale = np.array([res[k + "_um"] for k in "xyz"])
    field = pm._signals(doc, range(pm.CUTOFF + 1))
    norm = pm._median(field[pm.CUTOFF])
    if norm <= 0:
        return None
    edges = pm._edges(doc, pm.CUTOFF)
    paths = []
    for start in sorted(field[0]):
        path, _ = pm._follow(edges, (0, start), pm.CUTOFF)
        if path is None or any(path[t] not in field[t] for t in pm.FRAMES[:-1]):
            continue
        if any(point not in field[t] for t, point in enumerate(path)):
            raise ValueError("Incomplete observations on the original cutoff roster")
        paths.append(path)
    if not paths:
        return None
    raw = np.array([[field[t][p] for t, p in enumerate(path)] for path in paths])
    volume = raw[:, :, 1]
    signal = raw[:, :, 0] / volume / norm
    quality = confidence(volume)
    xyz = np.array(paths) * scale

    def gap(t):
        all_positions = np.array(list(field[t])) * scale
        d = np.linalg.norm(xyz[:, t, None, :] - all_positions, axis=-1)
        return np.partition(d, 1, axis=1)[:, 1]

    x = pd.DataFrame(
        {
            "persistence": signal[:, -1],
            "two": (signal[:, 0] + signal[:, -1]) / 2,
            "depth_mean": xyz[:, :, 2].mean(axis=1),
            "gap_change": gap(pm.CUTOFF) - gap(0),
            **{name: estimate(signal, quality, *spec) for name, spec in ARMS.items()},
        }
    )
    if not np.isfinite(x).all().all():
        raise ValueError("Nonfinite predictors")
    return x, [path[-1] for path in paths], norm


def movie(folder, name):
    content = (folder / name).read_bytes()
    original = name in get_tracks.FILES
    (get_tracks.verify if original else pm.verify)(name, content)
    doc = json.loads(content)
    roster = observed(doc)
    if roster is None:
        return None
    x, last, norm = roster
    stem = Path(name).stem
    prefix = pm.acquisition(stem)
    x["movie"] = stem
    x["condition"] = "original" if original else pm.RECORDINGS[name].condition
    x["prefix"] = prefix
    x["date"] = stem[1:9] if original else ("rnd423" if prefix == "rnd432" else prefix)
    # Resolve follow-up only after all roster features have been computed.
    edges = pm._edges(doc, pm.TARGET)
    target = pm._signals(doc, [pm.TARGET])[pm.TARGET]
    labels = []
    for point in last:
        path, _ = pm._follow(edges, (pm.CUTOFF, point), pm.TARGET)
        if path is None or path[-1] not in target:
            labels.append(np.nan)
        else:
            total, volume = target[path[-1]]
            labels.append(total / volume / norm)
    return x.assign(future=labels)


def predictions(train, query):
    """Train the same two-feature regression around every candidate average."""
    if "future" in query or set(train.movie) & set(query.movie):
        raise ValueError("Remove evaluation outcomes and keep movies disjoint")
    if not len(train) or not np.isfinite(train.future).all():
        raise ValueError("Training needs complete examples")
    output = {"persistence": query.persistence.to_numpy()}
    for name in ["two", *ARMS]:
        base = query[name].to_numpy()
        output[name] = base
        output[name + "_geometry"] = base + night_time.adjust(
            train[GEOMETRY].to_numpy(),
            query[GEOMETRY].to_numpy(),
            (train.future - train[name]).to_numpy(),
            train.movie.to_numpy(),
            None,
        )
    return output


def folds(frame, predictor=predictions):
    source = frame[frame.condition.eq("original") & frame.future.notna()]
    rows = []
    for (name, condition, prefix, date), group in frame.groupby(
        ["movie", "condition", "prefix", "date"]
    ):
        tests = ("movie", "date") if condition == "original" else ("transfer",)
        for split in tests:
            train = source
            if split != "transfer":
                train = source[~source[split].isin(group[split])]
            estimates = predictor(train, group.drop(columns="future"))
            y = group.future.to_numpy()
            keep = np.isfinite(y)
            for model, pred in estimates.items():
                if not np.isfinite(pred).all() or not keep.any():
                    raise ValueError("Missing prediction or unscorable movie")
                rows.append(
                    {
                        "split": split,
                        "movie": name,
                        "condition": condition,
                        "prefix": prefix,
                        "date": date,
                        "model": model,
                        "train_n": len(train),
                        "forecasts": len(y),
                        "retained": keep.sum(),
                        "lost": (~keep).sum(),
                        "mae": np.mean(np.abs(pred[keep] - y[keep])),
                    }
                )
    return pd.DataFrame(rows)


def summary(rows):
    report = []
    transfer = rows[rows.split.eq("transfer")]
    ablation = transfer[transfer.prefix.ne("WKS220")]
    groups = [
        ("movie", rows[rows.split.eq("movie")], "movie"),
        ("date", rows[rows.split.eq("date")], "movie"),
        ("ablation_all", ablation, "prefix"),
        ("ablation_all", ablation, "date"),
        ("ablation_all", ablation, "retained"),
        *((label, subset, "prefix") for label, subset in ablation.groupby("condition")),
        ("WKS220", transfer[transfer.prefix.eq("WKS220")], "prefix"),
    ]
    for label, group, weight in groups:
        for model, data in group.groupby("model"):
            if weight == "retained":
                score = np.average(data.mae, weights=data.retained)
            else:
                score = data.groupby(weight).mae.mean().mean()
            report.append(
                {
                    "evaluation": label,
                    "weight": weight,
                    "model": model,
                    "movies": len(data),
                    "forecasts": data.forecasts.sum(),
                    "retained": data.retained.sum(),
                    "lost": data.lost.sum(),
                    "mae": score,
                }
            )
    return pd.DataFrame(report)


def verify(fits, reference, primary=PRIMARY):
    """Ensure both sides reproduce earlier geometry and baseline scores per movie."""
    old = pd.read_csv(reference / "time/folds.csv")
    original = old[
        old.model.isin(["persistence", "anchor", "ordinary_geometry"])
    ].copy()
    original["model"] = original.model.replace(
        {"anchor": "two", "ordinary_geometry": "two_geometry"}
    )
    original = original.rename(columns={"holdout": "split", "test_n": "retained"})
    extra = pd.read_csv(reference / "holdout/movies.csv").rename(
        columns={"geometry": "two_geometry", "ok": "retained"}
    )
    anchors = ["persistence", "two", "two_geometry"]
    other = extra.melt(
        id_vars=["movie", "retained"],
        value_vars=anchors,
        var_name="model",
        value_name="mae",
    ).assign(split="transfer")
    keys = ["split", "movie", "model", "retained"]
    published = pd.concat([original[keys + ["mae"]], other])
    current = fits.loc[fits.model.isin(anchors), keys + ["mae"]]
    matched = current.merge(published, how="outer", on=keys, validate="one_to_one")
    if not np.allclose(matched.mae_x, matched.mae_y, rtol=0, atol=5.1e-9):
        raise ValueError(
            "Could not reproduce prior forecasts on the same scored tracks"
        )
    windows = pd.read_csv(reference / "sequence/windows.csv").query("begin == 0")
    by_movie = fits[fits.split.ne("date") & fits.model.eq(primary)]
    before = windows.set_index("movie").forecastable.sort_index()
    after = by_movie.set_index("movie").forecasts.sort_index()
    if not before.equals(after):
        raise ValueError("Changed the cutoff roster sizes")


def decisions(report):
    values = report.pivot(index=["evaluation", "weight"], columns="model", values="mae")
    original = values.loc[[("movie", "movie"), ("date", "movie")]]
    extra = values.loc[[("ablation_all", "prefix"), ("WKS220", "prefix")]]
    return {
        "original": all(
            original.loc[(s, "movie"), PRIMARY] <= lim
            for s, lim in night_time.LIMITS.items()
        ),
        "shift": (original[PRIMARY] < original.volume_geometry).all(),
        "volume": (original[PRIMARY] < original.shift_geometry).all(),
        "timing": (original[PRIMARY] < original.middle_geometry).all(),
        "transfer": (extra[PRIMARY] < extra[["two", "persistence"]].min(axis=1)).all(),
    }


def read(training, data):
    return pd.concat(
        [
            *(movie(training, name) for name in sorted(get_tracks.FILES)),
            *(movie(data, name) for name in sorted(pm.RECORDINGS)),
        ],
        ignore_index=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, default=Path("data/tracks"))
    parser.add_argument("--data", type=Path, default=Path("data/perturbations"))
    parser.add_argument("--results", type=Path, default=Path("results/night"))
    parser.add_argument("--out", type=Path, default=Path("runs/night/reliability"))
    args = parser.parse_args()
    data = read(args.training, args.data)
    fits = folds(data)
    verify(fits, args.results)
    report = summary(fits)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in (("folds", fits), ("summary", report)):
        table.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    print(
        report.pivot(index="model", columns=["evaluation", "weight"], values="mae")
        .round(5)
        .to_string()
    )
    print({name: bool(outcome) for name, outcome in decisions(report).items()})


if __name__ == "__main__":
    main()
