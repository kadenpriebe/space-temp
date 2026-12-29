"""Replay seven observation horizons and rank the eventual marker levels of descendants."""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from . import night_lineage as model
from . import night_teague as t

START = 5
HOURS = (6, 12, 18, 24, 30, 36, 40)
MODES = ("current_cells", "families", "fixed_families", "consecutive")
TRACKING = [
    "h2b",
    "x",
    "y",
    "area",
    "aspect",
    "shape",
    "density",
    "movement",
    "displacement",
    "branches",
    "since",
    "coverage",
    "mean_shape",
    "mean_density",
    *(f"{name}{i}" for name in ("h2b", "area") for i in range(4)),
]
CURRENT = [*TRACKING, "now", "near", "spread", "contrast"]
MEAN = [*CURRENT, "mean"]
ORDERED = [*MEAN, *(f"time{i}" for i in range(4))]
ARMS = {
    "tracking": TRACKING,
    "current": CURRENT,
    "ends": [*CURRENT, "visit0"],
    "five": [*CURRENT, *(f"visit{i}" for i in range(4))],
    "mean": MEAN,
    "sorted": [*MEAN, *(f"size{i}" for i in range(4))],
    "ordered": ORDERED,
    "spatial": [*ORDERED, *(f"near{i}" for i in range(4))],
}
METHODS = [*ARMS, "reassigned"]
CHECKS = {"dense": "five", "timing": "sorted", "pairing": "reassigned"}


@dataclass(frozen=True)
class View:
    meta: pd.DataFrame
    x: pd.DataFrame


def cutoff(hour):
    return START + 6 * hour


def truncate(g, last):
    """Truncate links before measuring branch degrees. No post-cutoff metadata."""
    if last > g.cutoff:
        raise ValueError("Graph does not reach the cutoff")
    n = np.searchsorted(g.frame, last, side="right")
    return replace(
        g,
        cutoff=last,
        all_cells=g.all_cells[:last],
        frame=g.frame[:n].copy(),
        cell_id=g.cell_id[:n].copy(),
        edges=g.edges[g.edges[:, 1] < n],
    )


def ancestry(g):
    """Rows end at every live cell now, columns are observed nodes since time zero."""
    src, dst = g.edges.T
    if (g.frame[src] >= g.frame[dst]).any() or np.bincount(
        dst, minlength=len(g.frame)
    ).max() > 1:
        raise ValueError("Need a unique earlier ancestor")
    parent = np.full(len(g.frame), -1)
    parent[dst] = src
    active = np.flatnonzero(g.frame == g.cutoff)
    nodes = np.full((len(active), g.cutoff - START + 1), -1)
    while (active >= 0).any():
        rows = np.flatnonzero(active >= 0)
        col = g.frame[active[rows]] - START
        keep = col >= 0
        nodes[rows[keep], col[keep]] = active[rows[keep]]
        active[rows] = parent[active[rows]]
    return nodes


def eligible(measured):
    n = measured.shape[1] - 1
    if n <= 0 or n % 4:
        raise ValueError("Expected four equal intervals and a final observation")
    blocks = measured[:, :-1].reshape(len(measured), 4, -1)
    return (
        measured[:, :: n // 4].all(axis=1)
        & (measured.mean(axis=1) >= 0.8)
        & (blocks.mean(axis=2) >= 0.5).all(axis=1)
    )


def context(cells):
    """Frame-only summaries over every visible nucleus, excluding the focal ID."""
    xy = cells[:, 2:4]

    def local(ids):
        if len(ids) < 2:
            raise ValueError("Not enough measured neighbors")
        d, j = cKDTree(xy[ids]).query(xy, k=min(len(ids), 7), workers=1)
        idx = ids[j]
        d[idx == np.arange(len(cells))[:, None]] = np.inf
        chosen = np.argsort(d, axis=1, kind="stable")[:, :6]
        return np.take_along_axis(d, chosen, axis=1), np.take_along_axis(
            idx, chosen, axis=1
        )

    d, _ = local(np.arange(len(cells)))
    density = np.nanmean(np.where(np.isfinite(d), d, np.nan), axis=1)
    dist, idx = local(np.flatnonzero(np.isfinite(cells[:, 0])))
    neighbors = np.where(np.isfinite(dist), cells[idx, 0], np.nan)
    return np.column_stack(
        [density, np.nanmean(neighbors, axis=1), np.nanstd(neighbors, axis=1)]
    )


def quarters(x):
    return np.nanmean(x[:, :-1].reshape(len(x), 4, -1), axis=2)


def summarize(g, local):
    if len(local) != g.cutoff:
        raise ValueError("Neighborhoods must end at the cutoff")
    nodes = ancestry(g)
    raw = np.concatenate(g.all_cells)
    neighbors = np.concatenate(local)
    valid = (nodes >= 0) & np.isfinite(raw[nodes, 0])
    keep = eligible(valid)
    nodes, valid = nodes[keep], valid[keep]
    if not len(nodes):
        raise ValueError("Empty forecast cohort")
    seen = nodes >= 0
    x = np.where(seen[:, :, None], raw[nodes], np.nan)
    local = np.where(seen[:, :, None], neighbors[nodes], np.nan)
    signal = np.where(valid, x[:, :, 0], np.nan)
    now = x[:, -1]
    split = seen & (np.bincount(g.edges[:, 0], minlength=len(g.frame))[nodes] > 1)
    branches = split.sum(axis=1)
    raw_features = pd.DataFrame(
        {
            "h2b": now[:, 1],
            "x": now[:, 2],
            "y": now[:, 3],
            "area": now[:, 4],
            "aspect": now[:, 5] / now[:, 6],
            "shape": now[:, 7],
            "density": local[:, -1, 0],
            "movement": np.nanmean(
                np.linalg.norm(np.diff(x[:, :, 2:4], axis=1), axis=2), axis=1
            ),
            "displacement": np.linalg.norm(now[:, 2:4] - x[:, 0, 2:4], axis=1),
            "branches": branches,
            "since": np.where(branches, split[:, ::-1].argmax(axis=1), nodes.shape[1]),
            "coverage": seen.sum(axis=1),
            "mean_shape": np.nanmean(x[:, :, 7], axis=1),
            "mean_density": np.nanmean(local[:, :, 0], axis=1),
            "now": now[:, 0],
            "near": local[:, -1, 1],
            "spread": local[:, -1, 2],
            "contrast": now[:, 0] - local[:, -1, 1],
            "mean": np.nanmean(signal[:, :-1], axis=1),
        }
    )
    blocks = quarters(signal)
    for name, data in (
        ("h2b", quarters(x[:, :, 1])),
        ("area", quarters(x[:, :, 4])),
        ("visit", signal[:, : -1 : (nodes.shape[1] - 1) // 4]),
        ("time", blocks),
        ("size", np.sort(blocks, axis=1)),
        ("near", quarters(local[:, :, 1])),
    ):
        raw_features[[f"{name}{i}" for i in range(4)]] = data
    if not np.isfinite(raw_features).all().all():
        raise ValueError("Nonfinite input summaries")
    features = raw_features.rank() / (len(nodes) + 1)
    founders = g.cell_id[nodes[:, 0]]
    donor = model.assignment(features[["now", "h2b", "branches"]].to_numpy(), founders)
    meta = pd.DataFrame(
        {
            "date": g.date,
            "movie": g.movie,
            "well": g.well,
            "cell": g.cell_id[nodes[:, -1]],
            "root": founders,
            "donor": donor,
            "visible": len(g.all_cells[-1]),
        }
    )
    return View(meta, features)


def inputs(folder, date):
    """Cache only frame-local neighbor summaries, adding frames as the clock advances."""
    parts = {h: [] for h in HOURS}
    for graph in t.graphs(folder, date):
        local = []
        for h in HOURS:
            g = truncate(graph, cutoff(h))
            local.extend(context(frame) for frame in g.all_cells[len(local) :])
            parts[h].append(summarize(g, local))
    result = {}
    for h, fields in parts.items():
        m = pd.concat([p.meta for p in fields], ignore_index=True)
        m["donor"] += m.index.to_numpy() - m.groupby("movie").cumcount().to_numpy()
        if not m.iloc[m.donor].movie.reset_index(drop=True).equals(m.movie):
            raise ValueError("Reassignment crossed a field boundary")
        result[h] = View(m, pd.concat([p.x for p in fields], ignore_index=True))
    return result


def terminal_graph(g, registration):
    """Only for scoring or training. Trace each terminal nucleus to observed cutoffs."""
    by_live, _, markers = registration
    nodes = ancestry(g)
    tips = g.cell_id[nodes[:, -1]]
    y = np.full((len(nodes), len(t.MARKERS)), np.nan)
    for i, key in enumerate(tips):
        loc = by_live.get(key, ())
        if len(loc) == 1 and np.isfinite(markers[loc[0]]).all():
            y[i] = markers[loc[0]]
    valid = np.isfinite(y).all(axis=1)
    if not valid.any():
        raise ValueError("No paired terminal cells")
    # Average integer or half-integer ranks first. Dividing beforehand
    # can split exact ties among descendants with the same mean rank.
    y[valid] = rankdata(y[valid], axis=0)
    rows = pd.DataFrame(y, columns=t.MARKERS)
    rows["movie"] = g.movie
    rows["registered"] = valid
    for h in (0, *HOURS):
        col = cutoff(h) - START
        node = nodes[:, col]
        rows[f"at_{h}"] = np.where(node >= 0, g.cell_id[node], -1)
        rows[f"continuous_{h}"] = (nodes[:, col:] >= 0).all(axis=1)
    return rows


def endpoints(folder, date):
    data = t._payload(folder, date)
    parts = []
    for j in range(1, t.FIELDS[date] + 1):
        graph = t._graph(data, date, j, t.FRAMES[date])
        parts.append(terminal_graph(graph, t._registration(data, graph)))
    return pd.concat(parts, ignore_index=True)


def descendants(terminal, hour, strict=False):
    col = f"at_{hour}"
    observed = terminal[col] > 0
    if strict:
        observed &= terminal[f"continuous_{hour}"]
    grouped = terminal[observed].groupby(["movie", col])
    n = terminal.groupby("movie").registered.sum()
    table = grouped[list(t.MARKERS)].mean().div(n, axis="index", level="movie")
    table["terminal"] = grouped.size()
    table["matches"] = grouped.registered.sum()
    return table.reset_index().rename(columns={col: "cell"})


def attach(meta, table):
    joined = meta[["movie", "cell"]].merge(
        table, on=["movie", "cell"], how="left", validate="one_to_one"
    )
    joined[["terminal", "matches"]] = (
        joined[["terminal", "matches"]].fillna(0).astype(int)
    )
    if not joined[["movie", "cell"]].equals(meta[["movie", "cell"]]):
        raise ValueError("Outcome keys out of order")
    return joined


def training(source, terminal):
    records = {}
    for h, v in source.items():
        if set(v.meta.date) != {t.TRAIN} or set(v.meta.movie) != set(terminal.movie):
            raise ValueError("Endpoint fitting requires the training date")
        joined = attach(v.meta, descendants(terminal, h))
        scored = joined[joined.matches > 0]
        y = scored.groupby("movie")[list(t.MARKERS)].rank(pct=True)
        if scored.movie.nunique() != 4:
            raise ValueError("Need every training field")
        records[h] = (v.x.loc[scored.index], y.to_numpy(), scored.movie.to_numpy())
    return records


def select(records):
    """Choose a setting per arm, shared across all seven horizons."""
    choices, report = {}, []
    for method, cols in ARMS.items():
        scores = []
        for features, y, field in records.values():
            x = features[cols].to_numpy()
            for movie in sorted(set(field)):
                held = field == movie
                predictions = model.grid(x[~held], y[~held], field[~held], x[held])
                scores.append(model.correlations(y[held], predictions))
        average = np.mean(scores, axis=(0, 2))
        best = int(np.argmax(average))
        choices[method] = best
        for k, (kind, p) in enumerate(model.GRID):
            report.append(
                {
                    "method": method,
                    "kernel": kind,
                    "penalty": p,
                    "train_validation_rho": average[k],
                    "selected": k == best,
                }
            )
    return choices, pd.DataFrame(report)


def shared_choice(selection):
    """Post hoc sensitivity. Pool source validation scores equally across arms."""
    grid = selection.pivot(
        index=["kernel", "penalty"], columns="method", values="train_validation_rho"
    ).reindex(index=model.GRID, columns=list(ARMS))
    if not np.isfinite(grid.to_numpy()).all():
        raise ValueError("Need the complete training grid")
    return int(np.argmax(grid.mean(axis=1).to_numpy()))


def forecast(records, choices, queries):
    all_forecasts = {}
    for h, v in queries.items():
        features, y, groups = records[h]
        if (
            set(v.meta.date) != {t.TEST}
            or set(v.meta.movie) & set(groups)
            or not v.x.index.equals(v.meta.index)
        ):
            raise ValueError("Expected a separate test date")
        predictions = {}
        n = len(v.meta)
        for method, cols in ARMS.items():
            query = v.x[cols].to_numpy()
            if method == "ordered":
                changed = query.copy()
                changed[:, len(CURRENT) :] = query[
                    v.meta.donor.to_numpy(), len(CURRENT) :
                ]
                query = np.vstack([query, changed])
            selected = model.grid(features[cols].to_numpy(), y, groups, query)[
                :, choices[method], :
            ]
            predictions[method] = selected[:n]
            if method == "ordered":
                predictions["reassigned"] = selected[n:]
        all_forecasts[h] = np.stack([predictions[m] for m in METHODS], axis=1)
        if not np.isfinite(all_forecasts[h]).all():
            raise ValueError("Invalid forecasts")
    return all_forecasts


def fixed_families(views, terminal):
    """Require stable starting-family membership and a fixed terminal target."""
    common = set.intersection(
        *(set(zip(v.meta.movie, v.meta.root, strict=True)) for v in views.values())
    )
    targets = descendants(terminal, 0)
    targets = targets[targets.matches > 0].set_index(["movie", "cell"])
    stable = targets.loc[targets.index.isin(common), list(t.MARKERS)]
    return {movie: frame.droplevel(0) for movie, frame in stable.groupby(level=0)}


def group_ranks(x, founder, units):
    ranks = rankdata(x, axis=0)
    return np.array([ranks[founder == key].mean(axis=0) for key in units])


def observations(mode, group, targets, predictions, stable):
    if mode == "fixed_families":
        units = stable.index.to_numpy()
        if not np.isin(units, group.root).all():
            raise ValueError("Fixed founder was absent")
        pred = group_ranks(predictions[group.index], group.root.to_numpy(), units)
        return stable.to_numpy(), pred
    matched = targets.loc[group.index]
    keep = matched.index[matched.matches > 0]
    truth = targets.loc[keep, list(t.MARKERS)].to_numpy()
    pred = predictions[keep]
    if mode == "families" and len(keep):
        family = group.root.loc[keep].to_numpy()
        units = np.unique(family)
        return group_ranks(truth, family, units), group_ranks(pred, family, units)
    return truth, pred


def coverage_row(h, group, main, strict, terminal, stable):
    got = main.loc[group.index]
    movie = group.movie.iloc[0]
    return {
        "date": group.date.iloc[0],
        "hour": h,
        "movie": movie,
        "well": group.well.iloc[0],
        "visible": group.visible.iloc[0],
        "eligible": len(group),
        "families": group.root.nunique(),
        "scored": int((got.matches > 0).sum()),
        "scored_families": group.root[got.matches > 0].nunique(),
        "fixed_families": len(stable),
        "no_terminal": int((got.terminal == 0).sum()),
        "unmatched": int(((got.terminal > 0) & (got.matches == 0)).sum()),
        "single": int((got.matches == 1).sum()),
        "multiple": int((got.matches > 1).sum()),
        "paired_descendants": int(got.matches.sum()),
        "registered_final": int(
            terminal.loc[terminal.movie == movie, "registered"].sum()
        ),
        "consecutive": int((strict.matches.loc[group.index] > 0).sum()),
    }


def score(views, terminal, forecasts=None):
    stable = fixed_families(views, terminal)
    rows, counts = [], []
    for h, v in views.items():
        direct = attach(v.meta, descendants(terminal, h))
        strict = attach(v.meta, descendants(terminal, h, True))
        for movie, group in v.meta.groupby("movie", sort=True):
            families = stable.get(movie, pd.DataFrame(columns=t.MARKERS))
            counts.append(coverage_row(h, group, direct, strict, terminal, families))
            if forecasts is None:
                continue
            for mode in MODES:
                truth, pred = observations(
                    mode,
                    group,
                    strict if mode == "consecutive" else direct,
                    forecasts[h],
                    families,
                )
                valid = len(truth) >= 5 and (np.ptp(truth, axis=0) > 0).all()
                rho = (
                    model.correlations(truth, pred)
                    if valid
                    else np.full((len(METHODS), len(t.MARKERS)), np.nan)
                )
                for i, marker in enumerate(t.MARKERS):
                    rows.append(
                        {
                            "hour": h,
                            "mode": mode,
                            "movie": movie,
                            "marker": marker,
                            "well": group.well.iloc[0],
                            "units": len(truth),
                            **dict(zip(METHODS, rho[:, i], strict=True)),
                        }
                    )
    return pd.DataFrame(rows), pd.DataFrame(counts)


def curves(fields):
    rows = []
    for (h, mode), group in fields.groupby(["hour", "mode"]):
        if (
            len(group) != 18
            or group.duplicated(["movie", "marker"]).any()
            or group.groupby("well").movie.nunique().to_dict() != {1: 3, 2: 3}
        ):
            raise ValueError("Expected all six fields and three markers")
        scopes = {
            "all": group,
            "well1": group[group.well == 1],
            "well2": group[group.well == 2],
            **{m: group[group.marker == m] for m in t.MARKERS},
        }
        for scope, part in scopes.items():
            # Equal numbers of fields in both wells. Preserve missing correlations.
            avg = part[METHODS].mean(skipna=False)
            rows.append(
                {
                    "hour": h,
                    "mode": mode,
                    "scope": scope,
                    **avg.to_dict(),
                    "gain_current": avg.ordered - avg.current,
                    "gain_tracking": avg.ordered - avg.tracking,
                    "gain_five": avg.ordered - avg.five,
                    "gain_sorted": avg.ordered - avg["sorted"],
                    "gain_reassigned": avg.ordered - avg.reassigned,
                    "gain_spatial": avg.spatial - avg.ordered,
                }
            )
    return pd.DataFrame(rows)


def decision(group):
    table = group.set_index("scope")
    if table[METHODS].isna().any().any():
        return {"status": "inconclusive"}
    gain = table.ordered - table[["tracking", "current"]].max(axis=1)
    wells = ["well1", "well2"]
    markers = int((gain.loc[list(t.MARKERS)] > 0).sum())
    both = bool((gain.loc[wells] > 0).all())
    passed = (
        table.ordered.loc["all"] >= 0.30
        and gain.loc["all"] >= 0.03
        and both
        and markers >= 2
    )
    flags = {}
    for name, col in {**CHECKS, "spatial": "spatial"}.items():
        delta = table[f"gain_{col}"]
        flags[name] = bool(delta.loc["all"] >= 0.02 and (delta.loc[wells] > 0).all())
    return {
        "status": "crossing" if passed else "below",
        "margin_both": gain.loc["all"],
        "both_wells": both,
        "markers_won": markers,
        **flags,
    }


def thresholds(curve):
    checks = pd.DataFrame(
        [
            {"hour": h, **decision(group)}
            for h, group in curve[curve["mode"] == "current_cells"].groupby("hour")
        ]
    )
    yes = checks.status.eq("crossing")
    checks["consecutive_start"] = yes & yes.shift(-1, fill_value=False)
    return checks


def run(folder):
    source = inputs(folder, t.TRAIN)
    source_y = endpoints(folder, t.TRAIN)
    records = training(source, source_y)
    choices, selection = select(records)
    queries = inputs(folder, t.TEST)
    forecasts = forecast(records, choices, queries)
    shared = shared_choice(selection)
    equal = forecast(records, dict.fromkeys(ARMS, shared), queries)
    # No test endpoints are resolved until all seven horizons have predictions.
    test_y = endpoints(folder, t.TEST)
    fields, coverage = score(queries, test_y, forecasts)
    _, train_counts = score(source, source_y)
    curve = curves(fields)
    shared_fields, _ = score(queries, test_y, equal)
    shared_fields = shared_fields[shared_fields["mode"] == "current_cells"]
    kind, penalty = model.GRID[shared]
    shared_curve = curves(shared_fields).assign(kernel=kind, penalty=penalty)
    return {
        "curve": curve,
        "fields": fields,
        "coverage": pd.concat([train_counts, coverage], ignore_index=True),
        "thresholds": thresholds(curve),
        "selection": selection,
        "shared": shared_curve,
        "shared_thresholds": thresholds(shared_curve),
        "shared_fields": shared_fields,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=t.DEFAULT)
    p.add_argument("--out", type=Path, default=Path("runs/night/horizon"))
    args = p.parse_args()
    outputs = run(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, df in outputs.items():
        df.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    curve = outputs["curve"]
    print(
        curve[(curve.scope == "all") & (curve["mode"] == "current_cells")]
        .round(4)
        .to_string(index=False)
    )
    print(outputs["thresholds"].to_string(index=False))


if __name__ == "__main__":
    main()
