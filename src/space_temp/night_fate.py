"""Retrospective contrast scores and tracking ablations for the two-hour Teague test."""

import argparse
import itertools
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from . import night_endpoint as ep
from . import night_endpoint_score as es
from . import night_lineage as lin
from . import night_teague as t

SOURCES = ("history", "registered")
MODES = ("single", "appearance", "reference", "history")
# Indices in night_endpoint.encode's reference vector. Keep all image features.
BLOCKS = {
    "movement": slice(9, 11),
    "h2b": slice(11, 14),
    "shape_z": slice(14, 29),
    "spacing": slice(29, 32),
}
SUBSETS = tuple(itertools.product((0, 1), repeat=len(BLOCKS)))
GRID = Path("results/night/endpoint/grid.csv")
SCORES = Path("results/night/endpoint-score/fields.csv")
# Columns are a common direction and two orthogonal contrasts in marker rank space.
BASIS = np.array([[1, 2, 0], [1, -1, 1], [1, -1, -1]]) / np.sqrt([3, 6, 2])
KEYS = ["source", "target", "mode"]


def contrasts(z):
    """Order is ISL1, SOX2, NANOG. Works with log intensities or forecast scores."""
    if t.MARKERS != ("ISL1", "SOX2", "NANOG") or z.shape[1] != 3:
        raise ValueError("Unexpected marker order")
    i, s, n = z.T
    return np.column_stack([i - n, i - s, i - 0.5 * (s + n), z.mean(axis=1)])


def unit(x):
    """Normalize centered ranks. Constant forecasts have zero contribution."""
    norm = np.linalg.norm(x, axis=0)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 1e-12)


def decompose(y, p):
    """Split the published three-marker mean into three additive contributions."""
    a, b = unit(ep.rank(y)), unit(ep.rank(p))
    return ((a @ BASIS) * (b @ BASIS)).sum(axis=0) / 3


def partial(y, p, controls):
    """Partial Spearman, using controls only in the scoring step."""
    if not np.isfinite(controls).all():
        raise ValueError("Nonfinite control")
    z = np.column_stack([np.ones(len(y)), ep.rank(controls)])
    if len(y) - np.linalg.matrix_rank(z) < 3:
        raise ValueError("Not enough residual degrees of freedom")

    def project(x):
        x = ep.rank(x)
        return unit(x - z @ np.linalg.lstsq(z, x, rcond=None)[0])

    return (project(y) * project(p)).sum(axis=0)


def basic(y, p):
    if len(y) < 5 or np.any(y <= 0) or not np.isfinite(y).all():
        raise ValueError("Need at least five rows and positive measured levels")
    markers = ep.correlation(y, p)
    if (np.ptp(y, axis=0) == 0).any():
        raise ValueError("Constant observed marker")
    target = contrasts(np.log(y))
    pred = contrasts(p)
    scores = ep.correlation(target, pred)
    parts = decompose(y, p)
    if not np.isclose(parts.sum(), markers.mean(), atol=1e-12, rtol=0):
        raise ValueError("Orthogonal contributions do not sum to raw score")
    return {
        "raw": markers.mean(),
        **dict(zip(t.MARKERS, markers, strict=True)),
        "part_common": parts[0],
        "part_isl1": parts[1],
        "part_other": parts[2],
        "ratio": scores[0],
        "isl1_sox2": scores[1],
        "isl1_both": scores[2],
        "common": scores[3],
    }


def measurements(y, p, controls, keep):
    """p is the unmodified forecast for all eligible cells, including any lost later."""
    observed, estimate = y[keep], p[keep]
    metrics = basic(observed, estimate)
    measured = contrasts(np.log(observed))[:, 0]
    predicted = contrasts(estimate)[:, 0]
    reranked = contrasts(ep.rank(p))[keep, 0]
    metrics["ratio_reranked"] = ep.correlation(measured, reranked)
    dapi = controls["fixed"][keep, 0]
    metrics["common_dapi"] = ep.correlation(dapi, estimate.mean(axis=1))
    metrics["ratio_dapi"] = ep.correlation(dapi, predicted)
    for name, control in controls.items():
        coeff = partial(
            np.column_stack([observed, measured]),
            np.column_stack([estimate, predicted]),
            control[keep],
        )
        metrics[f"raw_adj_{name}"] = coeff[:3].mean()
        metrics[f"ratio_adj_{name}"] = coeff[3]
    return {key: float(value) for key, value in metrics.items()}


def auc(outcome, scores):
    """Concordance of higher scores with the positive status, ties worth half."""
    n = outcome.sum()
    m = len(outcome) - n
    if not n or not m:
        raise ValueError("Need both outcomes to assess selection")
    return (rankdata(scores)[outcome].sum() - n * (n + 1) / 2) / (n * m)


def selection(pred, status, stored):
    registered = status == "ok"
    is_branch = status == "branch"
    scores = contrasts(pred)
    out = {}
    for key, value in [("ratio", scores[:, 0]), ("common", scores[:, 3])]:
        out[f"{key}_registered"] = auc(registered, value)
        out[f"{key}_branch"] = auc(is_branch, value)
        out[f"{key}_stored"] = auc(stored[registered], value[registered])
    return out


def pairs(y, p, fixed, founder):
    """Within a field, order measured log ratios using frozen rank contrasts."""
    n = len(y)
    i, j = np.triu_indices(n, 1)
    same = founder[i] == founder[j]
    ranks = rankdata(fixed, axis=0)
    close = np.all(np.abs(ranks[i] - ranks[j]) <= n / 10, axis=1)
    measured, predicted = contrasts(np.log(y))[:, 0], contrasts(p)[:, 0]
    truth = np.sign(measured[i] - measured[j])
    sign = np.sign(predicted[i] - predicted[j])
    for name, group in [
        ("different", ~same),
        ("matched", ~same & close),
        ("related", same),
    ]:
        keep = group & (truth != 0)
        score = (1 + truth[keep] * sign[keep]) / 2
        yield {
            "pairing": name,
            "n": len(score),
            "cells": len(np.unique(np.r_[i[keep], j[keep]])),
            "accuracy": score.mean() if len(score) else np.nan,
        }


def prediction(pred, w, source, mode):
    rows = pred[(pred.hours == 2) & (pred.movie == w.movie)].set_index("cell")
    if not rows.index.is_unique or sorted(rows.index) != sorted(w.ids):
        raise ValueError("Forecast roster mismatch")
    return rows.loc[w.ids, [f"{source}_{mode}_{m}" for m in t.MARKERS]].to_numpy()


def mask_tracking(encoded, subset):
    """Leave model dimensions, penalty, kernel and all snapshot features fixed."""
    x = encoded["reference"].copy()
    if x.shape[1] != 34 or not np.array_equal(
        x[:, np.r_[0:9, 32:34]], encoded["single"]
    ):
        raise ValueError("Changed snapshot features")
    for section, present in zip(BLOCKS.values(), subset, strict=True):
        if not present:
            x[:, section] = 0
    return x


def refit(folder, windows, pred):
    """Fit each tracking subset on the first date before resolving held-out labels."""
    if any(w.date != t.TEST for w in windows):
        raise ValueError("Expected second-date queries")
    grid = pd.read_csv(GRID)
    train = t.prefixes(folder, t.TRAIN, hours=2)
    encoded = [ep.encode(w) for w in train]
    query = [ep.encode(w) for w in windows]
    blocks, sensitivity = {}, {}
    offsets = np.cumsum([len(w.ids) for w in windows])[:-1]
    for source in SOURCES:
        labels = ep.source(folder, train, source)
        chosen = grid[(grid.hours == 2) & (grid.source == source) & grid.chosen]

        def selected(mode, chosen=chosen):
            setting = chosen[chosen["mode"] == mode]
            if len(setting) != 1:
                raise ValueError("Expected one setting for each locked model")
            return float(setting.width.iloc[0]), float(setting.penalty.iloc[0])

        # The two extreme subsets and the 11-feature snapshot get the entire
        # original 18-setting grid. The intermediate subsets get one setting.
        key = selected("reference")
        for subset in (None, *SUBSETS):
            if subset is None:
                mode = "single"
            elif all(subset):
                mode = "reference"
            elif not any(subset):
                mode = "padded"
            else:
                mode = "subset"

            def features(x, subset=subset):
                return x["single"] if subset is None else mask_tracking(x, subset)

            examples = [
                (features(x)[ok], y[ok])
                for x, (ok, y) in zip(encoded, labels, strict=True)
            ]
            x = np.concatenate([features(q) for q in query])
            options = [key] if mode == "subset" else ep.OPTIONS
            fits = ep.learn(examples, x, options)
            if mode in ("single", "reference"):
                locked = np.concatenate(
                    [prediction(pred, w, source, mode) for w in windows]
                )
                if not np.allclose(locked, fits[selected(mode)], atol=1e-10, rtol=0):
                    raise ValueError("Matched model differs from locked forecast")
            for option, values in fits.items():
                for w, part in zip(windows, np.split(values, offsets), strict=True):
                    if subset is not None and option == key:
                        blocks[source, w.movie, subset] = part
                    if mode != "subset":
                        sensitivity[source, w.movie, option, mode] = part
    return blocks, sensitivity


def attribution(scores):
    """Every order of adding the four groups gets equal weight."""
    if set(scores) != set(SUBSETS):
        raise ValueError("Need all feature subsets")
    n = len(BLOCKS)
    start = scores[(0,) * n]
    finish = scores[(1,) * n]
    out = {"snapshot_ref_settings": start}
    for j, group in enumerate(BLOCKS):
        out[group] = sum(
            (scores[s[:j] + (1,) + s[j + 1 :]] - scores[s]) / (n * comb(n - 1, sum(s)))
            for s in SUBSETS
            if not s[j]
        )
    if not np.allclose(sum(out.values()), finish, atol=1e-12, rtol=0):
        raise ValueError("Contributions do not add up")
    out["reference"] = finish
    return out


def outcome(data, w):
    """Reapply the exact registration to DAPI and area for score diagnostics only."""
    full = t._graph(data, t.TEST, w.field, t.FRAMES[t.TEST])
    registration = t._registration(data, full)
    observations = t._resolve(full, w, registration, "registered")
    primary = t._resolve(full, w, registration, "history")
    fixed = data[31 * t.FIELDS[t.TEST] + 4 + 11 * (w.field - 1)]
    # Duplicate ISL1 as a spot check of the live-to-fixed lookup.
    aux = np.column_stack([fixed.nucLevel[:, 0], fixed.nucArea, fixed.nucLevel[:, 1]])
    extra = t._resolve(full, w, (*registration[:2], aux), "registered")
    stored = primary.status == "ok"
    if (
        not np.array_equal(extra.status, observations.status)
        or not np.array_equal(extra.y[:, 2], observations.y[:, 0], equal_nan=True)
        or not np.array_equal(primary.y[stored], observations.y[stored])
    ):
        raise ValueError("Inconsistent fixed-image lookup")
    return observations, stored, extra.y[:, :2]


def reciprocal(w):
    """Every tracked link must be mutually nearest in XY among all visible nuclei."""
    keep = np.ones(len(w.ids), dtype=bool)
    for j in range(len(w.all_cells) - 1):
        for a, b in [(j, j + 1), (j + 1, j)]:
            xy = w.all_cells[b][:, 2:4]
            valid = np.flatnonzero(np.isfinite(xy).all(axis=1))
            d, idx = cKDTree(xy[valid]).query(w.xy[:, a], k=2)
            keep &= (d[:, 0] < d[:, 1]) & (valid[idx[:, 0]] + 1 == w.cell_ids[:, b])
    return keep


def diagnostics(g, w, fixed):
    nodes, root, splits = lin.ancestors(g, w)
    # A value of 145 also covers tracks lacking a recorded division in the day.
    age = np.where(splits.any(axis=1), splits.argmax(axis=1), lin.LAGS + 1)
    measured = (nodes >= 0) & np.isfinite(np.concatenate(g.all_cells)[nodes, 0])
    representative = pd.Series(w.ids).groupby(root).transform("min").to_numpy() == w.ids
    controls = {
        "fixed": fixed,
        "dapi": fixed[:, :1],
        "live": w.x[:, -1, [1, 4]],
        "lineage": np.column_stack([age, measured.sum(axis=1)]),
        "xy": w.xy[:, -1],
    }
    return representative, controls, root


def verify_scores(fields):
    """All marker scores for the two main rosters must equal the released scores."""
    ref = pd.read_csv(SCORES)
    keys = ["source", "target", "movie", "well", "mode", "n", "marker"]
    ref = ref[
        ref.source.isin(SOURCES)
        & ref.target.isin(SOURCES)
        & ref["mode"].isin(MODES)
        & (ref.hours == 2)
        & (ref.required == 2)
    ]
    obs = fields[fields.target.isin(SOURCES)].melt(
        id_vars=keys[:-1], value_vars=t.MARKERS, var_name="marker", value_name="rho"
    )
    if not np.allclose(
        ref.set_index(keys).rho.sort_index().to_numpy(),
        obs.set_index(keys).rho.sort_index().to_numpy(),
        rtol=0,
        atol=5.1e-9,
    ) or not ref.set_index(keys).sort_index().index.equals(
        obs.set_index(keys).sort_index().index
    ):
        raise ValueError("Published marker scores or evaluation roster changed")


def pool(fields, keys):
    """Equal fields per well. Equal wells. Sum counts without weighting scores."""
    if "n" not in fields or fields.duplicated([*keys, "movie"]).any():
        raise ValueError("Duplicate or missing field count")
    values = [c for c in fields if c not in [*keys, "movie", "well", "n"]]
    how = {"n": "sum", **{key: "sum" if key == "cells" else "mean" for key in values}}
    if not np.isfinite(fields[values].to_numpy()).all():
        raise ValueError("Nonfinite field metric")
    wells = fields.groupby([*keys, "well"], as_index=False).agg(how)
    return wells, wells.groupby(keys, as_index=False).agg(how)


def evaluate(folder):
    # Reconstruct the original forecasts first, including both windows in the lock.
    pred = es.check(folder)
    graphs = t.graphs(folder, t.TEST)
    windows = [t.window(g) for g in graphs]
    subsets, settings = refit(folder, windows, pred)
    data = t._payload(folder, t.TEST)
    rows, status, blocks, counts = [], [], [], []
    comparisons, sensitivity = [], []
    for graph, w in zip(graphs, windows, strict=True):
        obs, stored, fixed = outcome(data, w)
        representative, controls, root = diagnostics(graph, w, fixed)
        registered = obs.status == "ok"
        stable = reciprocal(w)
        masks = {
            "history": stored,
            "registered": registered,
            "additional": registered & ~stored,
            "founder": registered & representative,
            "reciprocal": registered & stable,
        }
        meta = {"movie": w.movie, "well": w.well}
        counts.append(
            {
                **meta,
                "eligible": len(w.ids),
                "reciprocal_eligible": stable.sum(),
                "founders": representative.sum(),
                "verified": obs.verified.sum(),
                "branch": (obs.status == "branch").sum(),
                **{k: v.sum() for k, v in masks.items()},
            }
        )
        for source in SOURCES:
            for mode in MODES:
                p = prediction(pred, w, source, mode)
                row = {"source": source, "mode": mode, **meta}
                status.append({**row, "n": len(p), **selection(p, obs.status, stored)})
                for result in pairs(
                    obs.y[registered],
                    p[registered],
                    fixed[registered],
                    root[registered],
                ):
                    comparisons.append({**row, **result})
                for target, keep in masks.items():
                    rows.append(
                        {
                            **row,
                            "target": target,
                            "n": keep.sum(),
                            **measurements(obs.y, p, controls, keep),
                        }
                    )
            keep = masks[source]
            for option in ep.OPTIONS:
                for mode in ("single", "padded", "reference"):
                    p = settings[source, w.movie, option, mode]
                    scores = basic(obs.y[keep], p[keep])
                    sensitivity.append(
                        {
                            "source": source,
                            **meta,
                            "n": keep.sum(),
                            "mode": mode,
                            "width": option[0],
                            "penalty": option[1],
                            "raw": scores["raw"],
                            "ratio": scores["ratio"],
                            "ratio_adj_fixed": partial(
                                contrasts(np.log(obs.y[keep]))[:, 0],
                                contrasts(p[keep])[:, 0],
                                fixed[keep],
                            ),
                        }
                    )
            for subset in SUBSETS:
                p = subsets[source, w.movie, subset]
                blocks.append(
                    {
                        "source": source,
                        **meta,
                        "n": keep.sum(),
                        **dict(zip(BLOCKS, subset, strict=True)),
                        **basic(obs.y[keep], p[keep]),
                    }
                )
    fields = pd.DataFrame(rows)
    verify_scores(fields)
    wells, summary = pool(fields, KEYS)
    _, availability = pool(pd.DataFrame(status), ["source", "mode"])
    _, pair_summary = pool(pd.DataFrame(comparisons), ["source", "mode", "pairing"])
    subset_wells, subset_summary = pool(pd.DataFrame(blocks), ["source", *BLOCKS])
    _, grid = pool(pd.DataFrame(sensitivity), ["source", "mode", "width", "penalty"])
    deletions = []
    for movie in sorted(fields.movie.unique()):
        mask = fields.source.eq(fields.target) & fields.movie.ne(movie)
        _, reduced = pool(fields.loc[mask], KEYS)
        keep = ["source", "mode", "n", "raw", "ratio", "ratio_adj_fixed"]
        deletions.append(reduced[keep].assign(omitted=movie))
    effects = []
    metrics = ["raw", "ratio", "common", "part_common", "part_isl1", "part_other"]
    for group, records in [("overall", subset_summary), ("well", subset_wells)]:
        for (source, well), frame in records.assign(
            well=records.well.astype(str) if group == "well" else "overall"
        ).groupby(["source", "well"]):
            values = {
                k: v.to_numpy()
                for k, v in frame.set_index(list(BLOCKS))[metrics].iterrows()
            }
            for name, value in attribution(values).items():
                effects.append(
                    {
                        "source": source,
                        "well": well,
                        "term": name,
                        **dict(zip(metrics, value, strict=True)),
                    }
                )
    return {
        "summary": summary,
        "wells": wells,
        "fields": fields,
        "coverage": pd.DataFrame(counts),
        "pairs": pd.DataFrame(comparisons),
        "pair_summary": pair_summary,
        "grid": grid,
        "omissions": pd.concat(deletions, ignore_index=True),
        "selection": availability,
        "subsets": subset_summary,
        "attribution": pd.DataFrame(effects),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=t.DEFAULT)
    parser.add_argument("--out", type=Path, default=Path("runs/night/fate"))
    args = parser.parse_args()
    outputs = evaluate(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in outputs.items():
        table.to_csv(args.out / (name + ".csv"), index=False, float_format="%.8f")
    a = outputs["summary"]
    b = outputs["attribution"]
    print(a[a.source == a.target].round(4).to_string(index=False))
    print(b[b.well == "overall"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
