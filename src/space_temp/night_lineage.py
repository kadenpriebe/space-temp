"""Lock protein forecasts based on 24 hours of observed cell ancestry."""

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from . import night_teague as t

LAGS = 144
PENALTIES = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3)
GRID = [(kind, p) for kind in ("linear", "mixed") for p in PENALTIES]
SNAPSHOT = [
    "now",
    "h2b",
    "x",
    "y",
    "area",
    "aspect",
    "circularity",
    "density",
    "near",
    "spread",
    "contrast",
]
TRACKED = SNAPSHOT + [
    "mean_h2b",
    "sd_h2b",
    "mean_area",
    "sd_area",
    "mean_shape",
    "mean_density",
    "displacement",
    "step",
    "branches",
    "since_split",
    "observed",
    "measured",
]
RECENT = TRACKED + ["recent_mean", "recent_sd", "first", "slope"]
DAY = RECENT + ["earlier"]
ARMS = {
    "snapshot": SNAPSHOT,
    "tracked": TRACKED,
    "recent": RECENT,
    "twelve": RECENT + ["twelve"],
    "sparse": RECENT + ["sparse"],
    "day": DAY,
    "sorted": DAY + [f"size{i}" for i in range(4)],
    "ordered": DAY + [f"epoch{i}" for i in range(4)],
    "spatial": DAY + ["earlier_near"],
}
METHODS = [*ARMS, "reassigned"]


@dataclass(frozen=True)
class Cohort:
    windows: tuple[t.Window, ...]
    meta: pd.DataFrame
    features: pd.DataFrame


def ancestors(g, w):
    """Walk observed links backwards. An empty frame stays empty, never interpolated."""
    if w.cutoff != g.cutoff or w.movie != g.movie or w.cutoff <= LAGS:
        raise ValueError("Need an aligned window and a full day of graph history")
    u, v = g.edges.T
    if (g.frame[u] >= g.frame[v]).any() or np.bincount(
        v, minlength=len(g.frame)
    ).max() > 1:
        raise ValueError("Expected a unique earlier parent at each linked node")
    parent = np.full(len(g.frame), -1)
    parent[v] = u
    idx = np.flatnonzero(g.frame == w.cutoff)[w.ids - 1]
    history = np.full((len(idx), LAGS + 1), -1)
    root = idx.copy()
    while (idx >= 0).any():
        active = np.flatnonzero(idx >= 0)
        root[active] = idx[active]
        lag = w.cutoff - g.frame[idx[active]]
        inside = lag <= LAGS
        history[active[inside], lag[inside]] = idx[active[inside]]
        idx[active] = parent[idx[active]]
    if (history[:, :13] < 0).any() or not np.array_equal(
        g.cell_id[history[:, :13]], w.cell_ids[:, ::-1]
    ):
        raise ValueError("Mismatch with the two-hour roster")
    splits = (history >= 0) & (np.bincount(u, minlength=len(g.frame))[history] > 1)
    return history, root, splits


def eligible(finite):
    if finite.shape[1] != LAGS + 1:
        raise ValueError("Expected 145 slots")
    six_hours = finite[:, :LAGS].reshape(len(finite), 4, 36).sum(axis=2)
    return (
        finite[:, :13].all(axis=1)
        & finite[:, ::36].all(axis=1)
        & (finite.sum(axis=1) >= 131)
        & (six_hours >= 29).all(axis=1)
    )


def neighborhood(cells, ids):
    """Density uses all nuclei. Signal statistics use up to six measured other nuclei."""
    if len(cells) < 2 or not np.isfinite(cells[:, 2:4]).all():
        raise ValueError("Need other nuclei with locations")
    dist = cdist(cells[ids, 2:4], cells[:, 2:4])
    dist[np.arange(len(ids)), ids] = np.inf
    k = min(6, len(cells) - 1)
    density = np.partition(dist, k - 1, axis=1)[:, :k].mean(axis=1)
    dist[:, ~np.isfinite(cells[:, 0])] = np.inf
    chosen = np.argsort(dist, axis=1, kind="stable")[:, :k]
    signal = np.where(
        np.isfinite(np.take_along_axis(dist, chosen, axis=1)), cells[chosen, 0], np.nan
    )
    if not np.isfinite(signal).any(axis=1).all():
        raise ValueError("No measured neighbors")
    return density, np.nanmean(signal, axis=1), np.nanstd(signal, axis=1)


def assignment(x, root):
    """One-to-one replacement within field. No donor can share the recipient's founder."""
    cost = cdist(x, x, metric="sqeuclidean")
    cost[root[:, None] == root[None, :]] = np.inf
    row, col = linear_sum_assignment(cost)
    if not np.array_equal(row, np.arange(len(x))) or (root[row] == root[col]).any():
        raise ValueError("No disjoint founder assignment")
    return col


def summarize(g, w):
    nodes, roots, splits = ancestors(g, w)
    data = np.concatenate(g.all_cells)
    signal = np.where(nodes >= 0, data[nodes, 0], np.nan)
    keep = eligible(np.isfinite(signal))
    nodes, roots, splits, signal = nodes[keep], roots[keep], splits[keep], signal[keep]
    if len(nodes) == 0:
        raise ValueError("Empty day cohort")
    signal[~np.isfinite(signal)] = np.nan
    observed = nodes >= 0
    earlier = signal[:, 13:]
    trajectory = np.where(observed[:, :, None], data[nodes], np.nan)
    density = np.full_like(signal, np.nan)
    near = np.full_like(signal, np.nan)
    for lag in range(LAGS + 1):
        valid = observed[:, lag]
        cell = g.cell_id[nodes[valid, lag]] - 1
        d, m, sd = neighborhood(g.all_cells[g.cutoff - lag - 1], cell)
        density[valid, lag] = d
        near[valid, lag] = m
        if lag == 0:
            spread = sd
    now = trajectory[:, 0, :]
    # Use displacements only where both adjacent frame measurements exist.
    step = np.linalg.norm(np.diff(trajectory[:, :, 2:4], axis=1), axis=2)
    n_splits = splits.sum(axis=1)
    time = np.arange(6, -7, -1)
    recent = signal[:, :13]
    raw = pd.DataFrame(
        {
            "now": now[:, 0],
            "h2b": now[:, 1],
            "x": now[:, 2],
            "y": now[:, 3],
            "area": now[:, 4],
            "aspect": now[:, 5] / now[:, 6],
            "circularity": now[:, 7],
            "density": density[:, 0],
            "near": near[:, 0],
            "spread": spread,
            "contrast": now[:, 0] - near[:, 0],
            "mean_h2b": np.nanmean(trajectory[:, :, 1], axis=1),
            "sd_h2b": np.nanstd(trajectory[:, :, 1], axis=1),
            "mean_area": np.nanmean(trajectory[:, :, 4], axis=1),
            "sd_area": np.nanstd(trajectory[:, :, 4], axis=1),
            "mean_shape": np.nanmean(trajectory[:, :, 7], axis=1),
            "mean_density": np.nanmean(density, axis=1),
            "displacement": np.linalg.norm(
                trajectory[:, 0, 2:4] - trajectory[:, -1, 2:4], axis=1
            ),
            "step": np.nanmean(step, axis=1),
            "branches": n_splits,
            "since_split": np.where(n_splits > 0, splits.argmax(axis=1), LAGS + 1),
            "observed": observed.sum(axis=1),
            "measured": np.isfinite(signal).sum(axis=1),
            "recent_mean": recent.mean(axis=1),
            "recent_sd": recent.std(axis=1),
            "first": recent[:, -1],
            "slope": recent @ time / (time @ time),
            "twelve": np.nanmean(signal[:, 13:73], axis=1),
            "sparse": signal[:, 36::36].mean(axis=1),
            "earlier": np.nanmean(earlier, axis=1),
            "earlier_near": np.nanmean(near[:, 13:], axis=1),
        }
    )
    chunks = np.nanmean(earlier[:, ::-1].reshape(len(nodes), 4, 33), axis=2)
    raw[[f"epoch{i}" for i in range(4)]] = chunks
    raw[[f"size{i}" for i in range(4)]] = np.sort(chunks, axis=1)
    if not np.isfinite(raw).all().all():
        raise ValueError("Nonfinite lineage summary")
    # Every cell here was visible at cutoff, including cells without later matches.
    x = raw.rank() / (len(raw) + 1)
    donor = assignment(x[["now", "recent_mean", "branches"]].to_numpy(), roots)
    x["reassigned"] = x.earlier.to_numpy()[donor]
    meta = pd.DataFrame(
        {
            "date": w.date,
            "movie": w.movie,
            "field": w.field,
            "well": w.well,
            "cell": w.ids[keep],
            "index_2h": np.flatnonzero(keep),
            "ancestor": g.cell_id[nodes[:, -1]],
            "founder": roots,
            "founder_frame": g.frame[roots],
            "divided": n_splits > 0,
            "measurements": np.isfinite(signal).sum(axis=1),
            "donor": w.ids[keep][donor],
        }
    )
    meta["representative"] = meta.groupby("founder").cell.transform("min") == meta.cell
    return meta, x


def cohort(folder, date):
    windows, metadata, features = [], [], []
    for graph in t.graphs(folder, date):
        w = t.window(graph)
        rows, x = summarize(graph, w)
        windows.append(w)
        metadata.append(rows)
        features.append(x)
    return Cohort(
        tuple(windows),
        pd.concat(metadata, ignore_index=True),
        pd.concat(features, ignore_index=True),
    )


def labels(folder, group, roster):
    """Resolve positions only after establishing every forecast row."""
    parts = []
    for w, o in zip(
        group.windows, t.resolve(folder, group.windows, roster=roster), strict=True
    ):
        rows = group.meta[group.meta.movie == w.movie]
        idx = rows.index_2h.to_numpy()
        if not np.array_equal(w.ids[idx], rows.cell):
            raise ValueError("Forecast and original window disagree")
        frame = pd.DataFrame(o.y[idx], columns=t.MARKERS, index=rows.index)
        parts.append(frame.assign(status=o.status[idx]))
    table = pd.concat(parts).sort_index()
    if not table.index.equals(group.meta.index):
        raise ValueError("Missing endpoint rows")
    return table


def roster(group):
    rows = []
    for w in group.windows:
        m = group.meta[group.meta.movie == w.movie]
        rows.append(
            {
                "date": w.date,
                "movie": w.movie,
                "well": w.well,
                "two_hours": len(w.ids),
                "eligible": len(m),
                "ancestors_24h": m.ancestor.nunique(),
                "founders": m.founder.nunique(),
                "from_frame_one": m.founder_frame.eq(1).sum(),
                "with_division": m.divided.sum(),
                "mean_observations": m.measurements.mean(),
            }
        )
    return pd.DataFrame(rows)


def correlations(truth, pred):
    """Spearman by marker. An optional middle axis indexes model settings."""
    if len(truth) < 5 or (np.ptp(truth, axis=0) == 0).any():
        raise ValueError("Fewer than five units or constant endpoint")
    a = rankdata(truth, axis=0)
    b = rankdata(pred, axis=0)
    if pred.ndim == 3:
        a = a[:, None, :]
    a -= a.mean(axis=0)
    b -= b.mean(axis=0)
    denom = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    return np.divide(
        (a * b).sum(axis=0), denom, out=np.zeros_like(denom), where=denom > 0
    )


def grid(x, y, groups, query):
    """Weighted, centered kernel ridge with a shared solve for the three markers."""
    if len(x) != len(groups) or not np.isfinite(y).all():
        raise ValueError("Complete source labels required")
    _, field, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = 1 / (len(counts) * counts[field])
    root = np.sqrt(weights)
    mu = weights @ y
    # Scale uniform ranks to unit population variance and average similarities
    # over input columns. No target-domain scales or marker outcomes enter.
    data = (np.vstack([x, query]) - 0.5) * np.sqrt(12)
    n = len(x)
    linear = data @ data[:n].T / data.shape[1]
    d = (data * data).mean(axis=1)
    mixed = (linear + np.exp(linear - 0.5 * (d[:, None] + d[None, :n]))) / 2
    pred = []
    for g in (linear, mixed):
        mean = g @ weights
        centered = g - mean[:, None] - mean[None, :n] + weights @ mean[:n]
        values, vectors = np.linalg.eigh(centered[:n] * root[:, None] * root[None, :])
        basis = root[:, None] * vectors
        projection = basis.T @ (y - mu)
        test = centered[n:] @ basis
        for penalty in PENALTIES:
            pred.append(
                test @ (projection / (np.maximum(values, 0)[:, None] + penalty)) + mu
            )
    return np.stack(pred, axis=1)


def fit(source, outcomes, target):
    """Fit exclusively to 210827. Reassigned uses the unmodified Day fit."""
    if set(source.meta.date) != {t.TRAIN} or set(target.meta.date) != {t.TEST}:
        raise ValueError("Unexpected date split")
    if not source.meta.index.equals(outcomes.index):
        raise ValueError("Training labels are misaligned")
    known = outcomes.status == "ok"
    groups = source.meta.loc[known, "movie"]
    if groups.nunique() != 4:
        raise ValueError("Need four training fields")
    levels = outcomes.loc[known, list(t.MARKERS)]
    y = levels.groupby(groups).rank(pct=True).to_numpy()
    groups = groups.to_numpy()
    forecasts = {}
    selection = []
    for name, cols in ARMS.items():
        x = source.features.loc[known, cols].to_numpy()
        scores = []
        for movie in sorted(set(groups)):
            held = groups == movie
            yhat = grid(x[~held], y[~held], groups[~held], x[held])
            scores.append(correlations(y[held], yhat))
        mean = np.mean(scores, axis=(0, 2))
        best = int(np.argmax(mean))
        for i, (kernel, penalty) in enumerate(GRID):
            selection.append(
                {
                    "method": name,
                    "kernel": kernel,
                    "penalty": penalty,
                    "mean_train_validation_rho": mean[i],
                    "selected": i == best,
                }
            )
        query = target.features[cols].to_numpy()
        n = len(query)
        if name == "day":
            swapped = target.features[[*RECENT, "reassigned"]].to_numpy()
            query = np.vstack([query, swapped])
        preds = grid(x, y, groups, query)[:, best, :]
        forecasts[name] = preds[:n]
        if name == "day":
            forecasts["reassigned"] = preds[n:]
    if not np.isfinite(np.stack(list(forecasts.values()))).all():
        raise ValueError("Nonfinite forecasts")
    return forecasts, pd.DataFrame(selection)


def fingerprint(target, forecasts):
    """Bind row IDs, ancestors, reassignment, live ranks and every predicted marker."""
    if (
        set(forecasts) != set(METHODS)
        or target.meta.duplicated(["movie", "cell"]).any()
    ):
        raise ValueError("Incomplete forecasts or duplicate keys")
    table = pd.concat([target.meta, target.features], axis=1)
    for name in METHODS:
        table[[f"{name}_{m}" for m in t.MARKERS]] = forecasts[name]
    records = []
    for w in target.windows:
        rows = table[table.movie == w.movie].sort_values("cell")
        payload = t.fingerprint(w) + rows.to_csv(
            index=False, float_format="%.6f", lineterminator="\n"
        )
        records.append(
            {
                "movie": w.movie,
                "forecast_n": len(rows),
                "sha256": hashlib.sha256(payload.encode()).hexdigest(),
            }
        )
    return pd.DataFrame(records)


def freeze(folder):
    source = cohort(folder, t.TRAIN)
    known = labels(folder, source, "registered")
    target = cohort(folder, t.TEST)
    if (len(source.meta), len(target.meta)) != (599, 359):
        raise ValueError("Day cohort changed")
    predictions, selection = fit(source, known, target)
    tables = {
        "cohort": pd.concat([roster(source), roster(target)], ignore_index=True),
        "selection": selection,
        "predictions": fingerprint(target, predictions),
    }
    return target, predictions, tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=t.DEFAULT)
    parser.add_argument("--out", type=Path, default=Path("runs/night/lineage"))
    args = parser.parse_args()
    query, _, outputs = freeze(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, df in outputs.items():
        df.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    print(f"Locked {len(query.meta)} forecasts in {len(query.windows)} fields.")


if __name__ == "__main__":
    main()
