"""Test the future-change estimator on static synthetic nuclei with noisy observations."""

import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from . import night_atlas as atlas
from . import night_change as change
from . import night_change_score as score

SCENARIOS = ("white", "ar80", "smooth", "shared", "gain")
SEEDS = (45817, 45818, 45819, 45820, 45821)
N = 200
TIMES = np.arange(-16, 9)
LAGS = np.abs(TIMES[:, None] - TIMES[None, :])
AR = np.linalg.cholesky(0.8**LAGS)
SMOOTH = np.linalg.cholesky(np.exp(-(LAGS**2) / 50) + np.eye(len(TIMES)) * 1e-12)
IDS = np.array([f"{atlas.GROUPS[i % len(atlas.GROUPS)]}{i:03d}" for i in range(N)])
INPUTS = {
    "catalog/roster.csv": "460e6b39ba521fcd553718129322fc5a336e9621830a97169b34c834157424b2",
    "spacing/history.csv": "0378de10147c946d572a8dbe80001e19b5959085c7d8c77ca1a0e86cc8dd84ae",
}


def metadata(folder=Path("results/night")):
    """Use only recording identifiers, group assignments and history counts."""
    for file, digest in INPUTS.items():
        if hashlib.sha256((folder / file).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed metadata in {file}")
    roster = pd.read_csv(
        folder / "catalog/roster.csv", keep_default_na=False, dtype={"date": str}
    )
    history = pd.read_csv(folder / "spacing/history.csv")
    train, held = atlas.split(roster)
    if (
        set(train + held) != set(history.movie)
        or history.movie.duplicated().any()
        or set(train) != set(history.loc[history.status.eq("development"), "movie"])
        or history.groupby("status").gene.nunique().to_dict()
        != {"development": 85, "held": 30}
    ):
        raise ValueError("Unexpected reporter split")
    return roster, history


def observe(scenario, level, common, white, noise):
    """No biological trend. Only the observation process changes."""
    if scenario == "white":
        return level + white
    if scenario == "ar80":
        return level + AR @ white
    if scenario == "smooth":
        return level + np.sqrt(0.9) * (SMOOTH @ noise) + np.sqrt(0.1) * white
    if scenario == "shared":
        return level + np.sqrt(0.45) * (SMOOTH @ noise + common) + np.sqrt(0.1) * white
    if scenario == "gain":
        return (1 + 0.03 * TIMES[:, None]) * level + white
    raise ValueError("Unknown synthetic noise process")


def movie(row, raw, xyz, sizes):
    """Create observed features from frames -16 to 0 and disjoint synthetic outcomes."""
    count = row.history17
    counts = np.r_[
        np.linspace(count, row.history5, 13)[:-1],
        np.linspace(row.history5, N, 5),
    ].astype(int)
    if not (12 < count <= row.history5 <= N and counts[-2] < N):
        raise ValueError("Invalid synthetic context size")
    lo, center, hi = np.percentile(raw[16], [25, 50, 75])
    scale = hi - lo
    if not scale > 0:
        raise ValueError("Zero cutoff spread")
    context = []
    for i, n in enumerate(counts):
        tab = pd.DataFrame(
            {
                "x": xyz[:n, 0],
                "y": xyz[:n, 1],
                "z": xyz[:n, 2],
                "size": sizes[:n],
                "blot": raw[i, :n],
            },
            index=IDS[:n],
        )
        x, _ = atlas.frame_features(tab, center, scale)
        context.append(x[:count])
    signal = (raw - center) / scale
    m = atlas.Movie(
        row.movie,
        row.gene,
        17,
        center,
        scale,
        IDS[:count],
        np.stack(context, axis=1),
        signal[:17, :count].T,
    )
    future = np.stack(
        [signal[17:20, :count].mean(0), signal[22:25, :count].mean(0)], axis=1
    )
    return m, future


def simulate(history, scenario, seed):
    """Use identical random draws across scenarios, even for unused components."""
    rng = np.random.default_rng(seed)
    latent = {
        gene: (2 * rng.standard_normal(N), SMOOTH @ rng.standard_normal((25, N)))
        for gene in sorted(set(history.gene))
    }
    movies, targets = {}, {}
    for row in history.itertuples():
        level, common = latent[row.gene]
        white, noise = rng.standard_normal((2, 25, N))
        raw = observe(scenario, level, common, white, noise)
        sizes = np.linspace(10, 15, N)
        rng.shuffle(sizes)
        xyz = rng.standard_normal((N, 3))
        movies[row.movie], targets[row.movie] = movie(row, raw, xyz, sizes)
    return movies, targets


def forecasts(movies, train, held, labels):
    """Apply the same model, training weights and baselines as the real challenge."""
    if set(labels) != set(train) or set(train) & set(held):
        raise ValueError("Development responses only")
    pred = {n: pd.DataFrame(index=movies[n].ids) for n in held}
    boundaries = np.cumsum([len(movies[n].ids) for n in held])[:-1]
    for mode in change.MODES:
        trainset = change.source(movies, train, labels, mode)
        keys = [mode, "reversed"] if mode == "ordered" else [mode]
        query = np.concatenate(
            [change.features(movies[n], k) for k in keys for n in held]
        )
        values = change.predict(*trainset, query)
        for key, part in zip(keys, np.split(values, len(keys)), strict=True):
            for n, v in zip(held, np.split(part, boundaries), strict=True):
                pred[n][key] = np.round(v, 7)
    for name, frame in pred.items():
        past = movies[name].signal[:, :-1]
        frame["raw_slope"] = np.round(past[:, -4:].mean(1) - past[:, :4].mean(1), 7)
        frame["earlier_level"] = np.round(past.mean(1), 7)
    return pred


def evaluate(roster, history, scenario, seed):
    train, held = atlas.split(roster)
    movies, labels = simulate(history, scenario, seed)
    predictions = forecasts(movies, train, held, {n: labels[n] for n in train})
    data = SimpleNamespace(movies=movies, roster=roster)
    coverage, rows, paired = score.records(
        data, predictions, {n: labels[n] for n in held}
    )
    if coverage.gene.nunique() != 30 or (coverage.n != coverage.forecasts).any():
        raise ValueError("Synthetic follow-up must be complete")
    _, avg = score.summarize(rows)
    results = [avg.assign(scope="within", recordings_or_pairs=len(held))]
    for tag, group in [("cross", paired), ("distinct", paired[paired.disjoint_dates])]:
        valid = group[group.n.ge(change.MINIMUM)]
        _, table = score.summarize(valid)
        count = len(valid[["from_movie", "to_movie"]].drop_duplicates())
        results.append(table.assign(scope=tag, recordings_or_pairs=count))
    metrics = pd.concat(results, ignore_index=True).assign(scenario=scenario, seed=seed)
    decision = score.decisions(avg).assign(scenario=scenario, seed=seed)
    return metrics, decision


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/night/null"))
    p.add_argument(
        "--seed", type=int, choices=SEEDS, help="Repeat only this synthetic draw"
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    roster, history = metadata()
    args.out.mkdir(parents=True, exist_ok=True)
    metrics, flags = [], []
    for seed in SEEDS if args.seed is None else [args.seed]:
        for scenario in SCENARIOS:
            table, decision = evaluate(roster, history, scenario, seed)
            metrics.append(table)
            flags.append(decision)
            print(
                seed,
                scenario,
                decision[["primary", "chronology"]].values.tolist(),
                flush=True,
            )
        # Each complete draw gives a reproducible checkpoint.
        for name, parts in [("metrics", metrics), ("decision", flags)]:
            pd.concat(parts, ignore_index=True).to_csv(
                args.out / (name + ".csv"), index=False, float_format="%.8f"
            )


if __name__ == "__main__":
    main()
