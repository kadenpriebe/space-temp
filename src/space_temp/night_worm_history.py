"""Compare snapshots and ordered histories on the established embryo forecast cohort."""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from . import night_worm as lock
from . import night_worm_score as scoring

PAST = ["prior", "mid1", "mid2", "mid3"]
PENALTIES = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3)
# Blocks describe normalized current signal, lineage, position, and successively
# earlier endpoints, unordered middle summaries and ordered changes.
ARMS = {
    "current": "c",
    "identity": "ci",
    "spatial": "cs",
    "combined": "cis",
    "pair": "cisp",
    "unordered": "cispu",
    "ordered": "cisput",
}
TEMPORAL = ("two", "pair", "unordered", "ordered")
LABELS = ["future", "status"]


def visible(data):
    """Construct all features without knowing whose tracks continue."""
    frame, _ = lock.forecasts(data)
    parts = []
    for movie, group in frame.groupby("movie", sort=True):
        cut = int(group.cutoff.iloc[0])
        obs = lock.rows(data / f"CD{movie}.csv", cut - lock.STEPS, cut)
        info = pd.read_csv(data / f"{movie}AuxInfo.csv").iloc[0]
        now = obs[obs.frame == cut].set_index("cell").sort_index()
        # Current neighborhood statistics include cells with no usable history.
        valid = now[np.isfinite(now[["blot", "x", "y", "z"]]).all(axis=1)]
        xyz = valid[["x", "y", "z"]].to_numpy() * [1, 1, float(info.zpixres)]
        ids = valid.index.get_indexer(group.cell)
        if (ids < 0).any() or (group.iqr <= 0).any():
            raise ValueError("Missing cutoff positions or nonpositive scale")
        distance = cdist(xyz[ids], xyz)
        distance[np.arange(len(ids)), ids] = np.inf
        nearest = np.argsort(distance, axis=1, kind="stable")[:, :12]
        med = now.blot.median()
        scale = group.iqr.iloc[0]
        field = (valid.blot.to_numpy() - med) / scale
        z = (xyz - xyz.mean(axis=0)) / np.maximum(xyz.std(axis=0), 1e-8)
        out = group.copy()
        out["center"] = med
        out["rank"] = valid.blot.rank(pct=True).to_numpy()[ids]
        out[["sx", "sy", "sz"]] = z[ids]
        out["radius"] = np.linalg.norm(z[ids], axis=1)
        near_d = np.take_along_axis(distance, nearest, axis=1)
        for n in (4, 12):
            signals = field[nearest[:, :n]]
            out[f"gap{n}"] = near_d[:, :n].mean(axis=1)
            out[f"near{n}"] = signals.mean(axis=1)
            out[f"spread{n}"] = signals.std(axis=1)
        past = obs.pivot(index="cell", columns="frame", values="blot")
        out[PAST] = past.loc[group.cell, range(cut - lock.STEPS, cut)].to_numpy()
        if not np.isfinite(out[PAST]).all().all() or not np.allclose(
            out.prior, out.older
        ):
            raise ValueError(
                "The established cohort requires all four earlier readings"
            )
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


def challenges(obs):
    """Match on cutoff information only. All forecastable cells participate."""
    if set(LABELS) & set(obs):
        raise ValueError("Follow-up data are not allowed")
    obs = obs.reset_index(drop=True)
    group = obs.cell.str.extract(r"^(ABa|ABp|MS|.)", expand=False)
    pairs = np.arange(len(obs))
    by_current = obs.sort_values(["persistence", "cell"])
    for _, sub in by_current.groupby([by_current.movie, group]):
        idx = sub.index.to_numpy()
        even = idx[: len(idx) // 2 * 2]
        pairs[even] = even.reshape(-1, 2)[:, ::-1].ravel()
    swapped = obs.copy()
    swapped[PAST] = obs.loc[pairs, PAST].to_numpy()
    # Update every representation of the older reading, including the fixed
    # forecast. Otherwise the simple average silently keeps the real history.
    swapped["two"] = (swapped.persistence + swapped.prior) / 2
    if "older" in swapped:
        swapped["older"] = swapped.prior
    variants = [obs, swapped]
    for order in itertools.permutations(PAST[1:]):
        if list(order) != PAST[1:]:
            shuffled = obs.copy()
            shuffled[PAST[1:]] = obs[list(order)].to_numpy()
            variants.append(shuffled)
    return pd.concat(variants, ignore_index=True)


def normalized(frame, signal):
    return ((frame[signal] - frame.center) / frame.iqr).to_numpy()


def blocks(table):
    c = normalized(table, "persistence")
    space = table[
        [
            "sx",
            "sy",
            "sz",
            "radius",
            "gap4",
            "gap12",
            "near4",
            "near12",
            "spread4",
            "spread12",
        ]
    ].to_numpy()
    old = normalized(table, "prior")
    mid = np.column_stack([normalized(table, col) for col in PAST[1:]])
    avg = mid.mean(axis=1)
    change = np.diff(np.column_stack([old, mid, c]), axis=1)
    return {
        "c": np.column_stack(
            [c, np.arcsinh(c), table["rank"], np.maximum(c, 0), np.maximum(c - 2, 0)]
        ),
        "s": np.column_stack([space, c - table.near4, c - table.near12, c * table.sz]),
        "p": np.column_stack(
            [old, np.arcsinh(old), c - old, np.arcsinh(c) - np.arcsinh(old)]
        ),
        "u": np.column_stack(
            [
                avg,
                np.arcsinh(avg),
                mid.std(axis=1),
                np.median(mid, axis=1),
                c - avg,
                avg - (c + old) / 2,
            ]
        ),
        "t": np.column_stack(
            [
                change,
                mid[:, 2] - mid[:, 0],
                change[:, -1] - change[:, 0],
                np.abs(change).mean(axis=1),
            ]
        ),
    }


def lineage(names, n):
    """Similarity is half exact name and half shared-prefix length normalized by lengths."""
    ids = pd.factorize(names)[0]
    k = (ids[:, None] == ids[None, :n]).astype(float)
    common = np.zeros_like(k)
    lengths = names.str.len().to_numpy()
    for length in range(1, int(lengths[:n].max()) + 1):
        codes = pd.factorize(names.str[:length])[0]
        common += (codes[:, None] == codes[None, :n]) & (lengths[None, :n] >= length)
    return 0.5 * (k + common / np.sqrt(lengths[:, None] * lengths[None, :n]))


def kernel(x, w, smooth):
    """Training-only scaling. Build test to train similarities, never test to test."""
    n = len(w)
    z = x - w @ x[:n]
    sd = np.sqrt(w @ (z[:n] ** 2))
    z[:, sd < 1e-8] = 0
    z /= np.maximum(sd, 1e-8)
    gram = z @ z[:n].T / z.shape[1]
    if smooth:
        diag = (z * z).mean(axis=1)
        gram = 0.5 * (gram + np.exp(gram - 0.5 * (diag[:, None] + diag[None, :n])))
    return gram


def weights(frame):
    sections = frame.groupby("date").movie.transform("nunique").to_numpy()
    counts = frame.groupby(["date", "movie"]).cell.transform("size").to_numpy()
    return 1 / (frame.date.nunique() * sections * counts)


def ridge(gram, w, changes, penalties):
    """One eigendecomposition gives both response scales at all fixed penalties."""
    n = len(w)
    root = np.sqrt(w)
    mean = gram @ w
    centered = gram - mean[:, None] - mean[None, :n] + w @ mean[:n]
    values, vectors = np.linalg.eigh(root[:, None] * centered[:n] * root[None, :])
    mu = w @ changes
    basis = root[:, None] * vectors
    response = basis.T @ (changes - mu)
    scaled = response[:, None, :] / (
        np.maximum(values, 0)[:, None, None] + np.array(penalties)[None, :, None]
    )
    pred = centered[n:] @ (basis @ scaled.reshape(n, -1))
    return np.clip(
        pred.reshape(len(pred), len(penalties), 2) + mu,
        changes.min(axis=0),
        changes.max(axis=0),
    )


def grid(train, obs, penalties=PENALTIES):
    """All predictions use the cutoff frame's center and IQR as their units."""
    if set(LABELS) & set(obs) or set(train.date) & set(obs.date):
        raise ValueError("Hold out whole acquisition dates and all query labels")
    if len(train) == 0 or not np.isfinite(train.future).all():
        raise ValueError("Training needs complete outcomes")
    estimates = {
        (key, "fixed", "signal", 0.0): normalized(obs, key) for key in lock.METHODS
    }
    w = weights(train)
    y, x = normalized(train, "future"), normalized(train, "persistence")
    changes = np.column_stack([y - x, np.arcsinh(y) - np.arcsinh(x)])
    anchor = normalized(obs, "persistence")
    table = pd.concat([train[obs.columns], obs], ignore_index=True)
    raw = blocks(table)
    name_kernel = lineage(table.cell, len(train))
    for kind in ("linear", "mixed"):
        gram = {"i": name_kernel}
        for key, features in raw.items():
            gram[key] = kernel(features, w, kind == "mixed")
        for arm, keys in ARMS.items():
            g = sum(gram[k] for k in keys) / len(keys)
            delta = ridge(g, w, changes, penalties)
            for j, penalty in enumerate(penalties):
                estimates[arm, kind, "signal", penalty] = anchor + delta[:, j, 0]
                estimates[arm, kind, "asinh", penalty] = np.sinh(
                    np.arcsinh(anchor) + delta[:, j, 1]
                )
        del gram
    if not np.isfinite(np.stack(list(estimates.values()))).all():
        raise ValueError("Nonfinite predictions")
    return estimates


def choose(loss):
    """Ties follow fixed candidate order, starting with persistence."""
    per_arm = {
        name: min((k for k in loss if k[0] == name), key=loss.get)
        for name in [*lock.METHODS, *ARMS]
    }
    static = min((k for k in loss if k[0] not in TEMPORAL), key=loss.get)
    temporal = min((k for k in loss if k[0] in TEMPORAL), key=loss.get)
    return {
        **per_arm,
        "snapshot": static,
        "history": temporal,
        "fallback": min([static, temporal], key=loss.get),
    }


def inner(train, penalties=PENALTIES):
    dates = sorted(train.date.unique())
    if len(dates) < 2:
        raise ValueError("Need at least two training dates")
    losses = []
    for date in dates:
        test = train[train.date == date]
        predictions = grid(
            train[train.date != date], test.drop(columns=LABELS), penalties
        )
        w = weights(test)
        y = normalized(test, "future")
        losses.append({k: float(w @ np.abs(v - y)) for k, v in predictions.items()})
    return {k: float(np.mean([loss[k] for loss in losses])) for k in losses[0]}


def fold(train, obs, penalties=PENALTIES):
    loss = inner(train, penalties)
    choices = choose(loss)
    test = challenges(obs)
    predictions = grid(train, test, penalties)
    rule = []
    estimates = {}
    for method, key in choices.items():
        arm, kernel_name, scale, penalty = key
        rule.append(
            {
                "method": method,
                "arm": arm,
                "kernel": kernel_name,
                "response": scale,
                "penalty": penalty,
                "inner_mae": loss[key],
            }
        )
        estimates[method] = predictions[key].reshape(-1, len(obs))
    # Post hoc sensitivity only. Match the settings selected within training
    # for unordered history, then drop all the earlier brightness observations.
    for name in ("identity", "combined"):
        key = (name, *choices["unordered"][1:])
        estimates["matched_" + name] = predictions[key].reshape(-1, len(obs))
    return estimates, pd.DataFrame(rule)


def sensitivity(group, history, reference, y):
    """Within one embryo, include missing rows in bounds, never in prediction errors."""
    idx = group.index.to_numpy()
    ok = group.status.to_numpy() == "ok"
    brighter = group["rank"].to_numpy() > 0.75
    gain = np.abs(y[idx] - reference[idx]) - np.abs(y[idx] - history[idx])
    radius = np.abs(history[idx] - reference[idx])
    low = np.where(ok, gain, -radius).mean()
    high = np.where(ok, gain, radius).mean()
    scale = group.iqr.iloc[0]

    def stratum(mask):
        measured = mask & ok
        return float(gain[measured].mean()) if measured.any() else np.nan

    return {
        "gain": stratum(np.ones_like(ok)),
        "raw_gain": stratum(np.ones_like(ok)) * scale,
        "all_lower": low,
        "all_upper": high,
        "brighter": stratum(brighter),
        "other": stratum(~brighter),
    }


def evaluate(obs, scored, penalties=PENALTIES):
    key = ["movie", "cell"]
    if set(LABELS) & set(obs) or not obs[key].equals(scored[key]):
        raise ValueError("Query cells must match locked order and exclude outcomes")
    complete = scored.status.eq("ok")
    records = []
    selections = []
    checks = []
    for date in sorted(obs.date.unique()):
        hold = obs.date.eq(date)
        subset = complete & ~hold
        train = pd.concat([obs.loc[subset], scored.loc[subset, LABELS]], axis=1)
        # Issue predictions for every held-out row, including those later lost.
        estimates, rules = fold(train, obs.loc[hold], penalties)
        selections.append(rules.assign(date=date))
        labels = scored.loc[hold].reset_index(drop=True)
        y = normalized(labels, "future")
        for movie, group in labels.groupby("movie"):
            kept = group.index[group.status == "ok"]
            if not len(kept):
                raise ValueError("No outcomes for a test movie")
            for k, pred in estimates.items():
                if k in (
                    "persistence",
                    "snapshot",
                    "identity",
                    "combined",
                    "matched_identity",
                    "matched_combined",
                ):
                    checks.append(
                        {
                            "date": date,
                            "movie": movie,
                            "reference": k,
                            **sensitivity(group, estimates["history"][0], pred[0], y),
                        }
                    )
                err = np.abs(pred[:, kept] - y[kept])
                records.append(
                    {
                        "date": date,
                        "movie": movie,
                        "forecast_n": len(group),
                        "retained": len(kept),
                        "method": k,
                        "mae": err[0].mean(),
                        "swap": err[1].mean(),
                        "disorder": err[2:].mean(),
                    }
                )
    movies = pd.DataFrame(records)
    cols = ["mae", "swap", "disorder"]
    dates = movies.groupby(["date", "method"], as_index=False)[cols].mean()
    summary = dates.groupby("method", as_index=False)[cols].mean()
    return {
        "movies": movies,
        "sensitivity": pd.DataFrame(checks),
        "dates": dates,
        "summary": summary,
        "selections": pd.concat(selections, ignore_index=True),
    }


def decision(dates):
    wide = dates.pivot(index="date", columns="method", values="mae")
    refs = wide[["snapshot", "persistence"]]
    wins = int((wide.history < refs.min(axis=1)).sum())
    passed = (
        len(wide) == 5 and wins >= 4 and wide.history.mean() <= 0.95 * refs.mean().min()
    )
    return ("pass" if passed else "miss"), wins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/worm"))
    parser.add_argument(
        "--lock", type=Path, default=Path("results/night/worm/predictions.csv")
    )
    parser.add_argument("--out", type=Path, default=Path("runs/night/worm-history"))
    args = parser.parse_args()
    obs = visible(args.data)
    scored = scoring.open_after_check(obs, args.data, args.lock)
    outputs = evaluate(obs, scored)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, frame in outputs.items():
        frame.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    print(outputs["summary"].round(6).to_string(index=False))
    print("Decision and date wins", decision(outputs["dates"]))


if __name__ == "__main__":
    main()
