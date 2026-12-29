"""Check the locked day-long forecasts before opening either test registration roster."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import night_lineage as lock
from . import night_teague as t

LOCK = "c1860e324238b4aeb039424b1e69b4cc5bb4705815017a5b05cff132729d31e1"
MODES = ("registered", "history", "founders", "representatives")


def open_after_check(folder, cohort, predictions):
    table = lock.fingerprint(cohort, predictions)
    digest = hashlib.sha256(
        table.to_csv(index=False, lineterminator="\n").encode()
    ).hexdigest()
    if digest != LOCK:
        raise ValueError(
            "Forecast fingerprint mismatch. Refusing to load test markers."
        )
    direct = lock.labels(folder, cohort, "registered")
    history = lock.labels(folder, cohort, "history")
    matched = history.status == "ok"
    if not direct[matched].equals(history[matched]):
        raise ValueError("Disagreement between registration rosters")
    return direct, history


def founder_ranks(values, founders):
    """Rank among scored cells, then average those ranks within each observed family."""
    ids, which, sizes = np.unique(founders, return_inverse=True, return_counts=True)
    means = np.zeros((len(ids), values.shape[1]))
    np.add.at(means, which, rankdata(values, axis=0))
    return means / sizes[:, None]


def by_field(group, truth, predictions, mode):
    kept = group.index[truth.status.loc[group.index] == "ok"]
    if mode == "representatives":
        kept = kept[group.representative.loc[kept]]
    observed = group.loc[kept]
    y = truth.loc[kept, list(t.MARKERS)].to_numpy()
    if not np.isfinite(y).all():
        raise ValueError("Missing target among retained cells")
    if mode == "founders":
        y = founder_ranks(y, observed.founder)
    row = {
        "mode": mode,
        "movie": group.movie.iloc[0],
        "well": group.well.iloc[0],
        "eligible": int(group.representative.sum())
        if mode == "representatives"
        else len(group),
        "retained": len(kept),
        "units": len(y),
        "founders": observed.founder.nunique(),
        "ancestors_24h": observed.ancestor.nunique(),
    }
    valid = len(y) >= 5 and (np.ptp(y, axis=0) > 0).all()
    rhos = {}
    for name in lock.METHODS:
        forecast = predictions[name][kept]
        if mode == "founders":
            forecast = founder_ranks(forecast, observed.founder)
        rhos[name] = (
            lock.correlations(y, forecast) if valid else np.full(len(t.MARKERS), np.nan)
        )
    return [
        {**row, "marker": marker, **{k: v[i] for k, v in rhos.items()}}
        for i, marker in enumerate(t.MARKERS)
    ]


def aggregate(fields):
    """No pooling across wells or silent omission of an unscorable field."""
    rows = []
    for mode, group in fields.groupby("mode", sort=False):
        if (
            len(group) != 18
            or group.movie.nunique() != 6
            or set(group.marker) != set(t.MARKERS)
            or group.duplicated(["movie", "marker"]).any()
            or group.groupby("well").movie.nunique().to_dict() != {1: 3, 2: 3}
        ):
            raise ValueError("Expected all six fields, two wells and three markers")
        for name in lock.METHODS:
            row = {"mode": mode, "method": name}
            if group[name].isna().any():
                row.update(
                    {key: np.nan for key in ["mean", "well1", "well2", *t.MARKERS]}
                )
            else:
                block = group.groupby(["well", "marker"])[name].mean().unstack()
                row["mean"] = block.mean(axis=0).mean()
                row["well1"] = block.loc[1].mean()
                row["well2"] = block.loc[2].mean()
                row.update(block.mean(axis=0).to_dict())
            rows.append(row)
    return pd.DataFrame(rows)


def decision(summary):
    primary = summary[summary["mode"] == "registered"].set_index("method")
    checks = [
        ("primary", "day", ["tracked", "recent"], 0.03),
        ("pairing", "day", ["reassigned"], 0.0),
        ("dense", "day", ["sparse"], 0.02),
        ("chronology", "ordered", ["sorted", "day"], 0.02),
        ("spatial", "spatial", ["day"], 0.02),
    ]
    result = []
    for name, method, baselines, margin in checks:
        cols = ["mean", "well1", "well2", *t.MARKERS]
        row = {
            "comparison": name,
            "method": method,
            "references": "+".join(baselines),
            "margin": margin,
        }
        if primary.loc[[method, *baselines], cols].isna().any().any():
            result.append({**row, "outcome": "inconclusive"})
            continue
        # For a joint comparison a win must be against every reference.
        gains = (
            primary.loc[method, cols].astype(float) - primary.loc[baselines, cols].max()
        )
        wins = int((gains[list(t.MARKERS)] > 0).sum())
        passed = (
            gains["mean"] >= margin
            and gains["well1"] > 0
            and gains["well2"] > 0
            and (name != "primary" or wins >= 2)
        )
        result.append(
            {
                **row,
                **gains.to_dict(),
                "markers_won": wins,
                "outcome": "pass" if passed else "miss",
            }
        )
    return pd.DataFrame(result)


def evaluate(cohort, predictions, direct, hist):
    meta = cohort.meta
    for table in (direct, hist):
        if (
            not meta.index.equals(table.index)
            or not table.status.isin(t.STATUSES).all()
        ):
            raise ValueError("Endpoint ordering or status mismatch")
    rows, coverage = [], []
    for movie, group in meta.groupby("movie", sort=True):
        for mode in MODES:
            truth = hist if mode == "history" else direct
            rows.extend(by_field(group, truth, predictions, mode))
        for mode, source in (("registered", direct), ("history", hist)):
            names = source.status.loc[group.index]
            coverage.append(
                {
                    "roster": mode,
                    "movie": movie,
                    "well": group.well.iloc[0],
                    "eligible": len(group),
                    **{reason: int((names == reason).sum()) for reason in t.STATUSES},
                }
            )
    fields = pd.DataFrame(rows)
    summary = aggregate(fields)
    return {
        "fields": fields,
        "coverage": pd.DataFrame(coverage),
        "summary": summary,
        "decision": decision(summary),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=t.DEFAULT)
    parser.add_argument("--out", type=Path, default=Path("runs/night/lineage-score"))
    args = parser.parse_args()
    cohort, forecasts, _ = lock.freeze(args.data)
    direct, hist = open_after_check(args.data, cohort, forecasts)
    outputs = evaluate(cohort, forecasts, direct, hist)
    args.out.mkdir(parents=True, exist_ok=True)
    for key, table in outputs.items():
        table.to_csv(args.out / f"{key}.csv", index=False, float_format="%.8f")
    print(outputs["decision"].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
