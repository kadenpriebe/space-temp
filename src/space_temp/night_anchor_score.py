"""Score the predeclared earlier-stage comparison after verifying both forecast sets."""

import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_anchor as anchor
from . import night_atlas as atlas
from . import night_atlas_fit as fit
from . import night_epic
from . import night_spacing as spacing
from .night_atlas_score import connected

LOCK = Path("results/night/anchor")
CASES = {
    "four": (4, False),
    "eight": (8, False),
    "four_common": (4, True),
    "eight_common": (8, True),
}
METHODS = list(anchor.METHODS)
COUNTS = [
    "cutoff_n",
    "history5",
    "forecast_n",
    "continuous",
    "nonfinite",
    "excluded_other_lead",
    "scored",
]
BOUNDS = [f"{name}_{end}" for name in ("dense", "snapshot") for end in ("low", "high")]
DIAGNOSTICS = [
    f"{name}_{key}" for name in anchor.PRIMARY for key in ("bias", "coverage")
]


def verify(data, predictions, tables, folder=LOCK):
    """Rebuild the fingerprints to detect changed, missing or reordered predictions."""
    expected = anchor.locks(data, predictions, tables["calibration"], tables["folds"])
    for key, df in expected.items():
        text = df.to_csv(index=False, float_format=anchor.FORMAT)
        if (folder / f"{key}.csv").read_text() != text:
            raise ValueError(f"Frozen {key} mismatch")


def overlap(history, old):
    """Compare windows only after locking the forecasts in the earlier window."""
    frame = history[["status", "movie", "gene", "cutoff"]].copy()
    frame = frame.rename(columns={"cutoff": "cut100"})
    frame["cut200"] = old.set_index("movie").loc[frame.movie, "cutoff"].to_numpy()
    if (frame.cut100 > frame.cut200).any():
        raise ValueError("Impossible stage ordering")
    frame["stage_difference"] = frame.cut200 - frame.cut100
    frame["overlap_frames"] = (25 - frame.stage_difference).clip(lower=0)
    frame["gap_frames"] = (frame.stage_difference - 25).clip(lower=0)
    return frame


def errors(pred, outcome, radii, other=None):
    y = outcome.y
    if len(pred) != len(y) or np.any(~outcome.continuous & np.isfinite(y)):
        raise ValueError("Inconsistent names or measurements")
    valid = np.isfinite(y)
    ok = valid.copy()
    if other is not None:
        ok &= np.isfinite(other.y)
    estimates = pred[METHODS].to_numpy()
    if not np.isfinite(estimates).all():
        raise ValueError("Nonfinite prediction")
    delta = estimates[ok] - y[ok, None]
    err = np.abs(delta)
    means = err.mean(axis=0) if ok.any() else np.full(len(METHODS), np.nan)
    row = {
        "forecast_n": len(y),
        "continuous": int(outcome.continuous.sum()),
        "nonfinite": int((outcome.continuous & ~valid).sum()),
        "excluded_other_lead": int((valid & ~ok).sum()),
        "scored": int(ok.sum()),
        "retained": ok.mean(),
        **dict(zip(METHODS, means, strict=True)),
    }
    for name in anchor.PRIMARY:
        i = METHODS.index(name)
        row[f"{name}_bias"] = delta[:, i].mean() if ok.any() else np.nan
        row[f"{name}_coverage"] = (
            (err[:, i] <= radii[name]).mean() if ok.any() else np.nan
        )
        if name != "anchor":
            # Positive means anchor has smaller absolute error.
            j = METHODS.index("anchor")
            gain = (err[:, i] - err[:, j]).sum()
            width = np.abs(estimates[~ok, i] - estimates[~ok, j]).sum()
            row[f"{name}_low"] = (gain - width) / len(y)
            row[f"{name}_high"] = (gain + width) / len(y)
    return row


def resolve(path, data, predictions, tables, folder=LOCK):
    verify(data, predictions, tables, folder)
    _, held = atlas.split(data.roster)
    info = data.roster.set_index("movie")
    history = data.history.set_index("movie")
    radii = tables["calibration"].pivot(
        index="lead", columns="method", values="radius80"
    )
    rows = []
    with zipfile.ZipFile(path) as archive:
        for name in held:
            movie = data.movies[name]
            y = spacing.outcomes(movie, archive.read(f"CD{name}.csv"))
            for case, (lead, common) in CASES.items():
                frame = predictions[lead]
                pred = frame[frame.movie.eq(name)]
                if not np.array_equal(pred.nucleus, movie.ids):
                    raise ValueError("Mismatched nuclei")
                stats = errors(
                    pred,
                    y[lead],
                    radii.loc[lead],
                    y[8 if lead == 4 else 4] if common else None,
                )
                rows.append(
                    {
                        "case": case,
                        "lead": lead,
                        "common": common,
                        "movie": name,
                        "gene": movie.gene,
                        "date": str(info.loc[name, "date"]),
                        "fusion": info.loc[name, "fusion"],
                        "cutoff_n": history.loc[name, "cutoff_n"],
                        "history5": history.loc[name, "history5"],
                        **stats,
                    }
                )
    # Earlier work reached this later stage. It was withheld from our input loader.
    old = pd.read_csv(fit.ROSTER, usecols=["movie", "cutoff"])
    return pd.DataFrame(rows), overlap(data.history, old)


def by_gene(df):
    grouped = df.groupby("gene")
    counts = grouped[COUNTS].sum()
    counts["movies"] = grouped.size()
    counts["movies_scored"] = grouped.scored.agg(lambda v: int((v > 0).sum()))
    counts["retained"] = counts.scored / counts.forecast_n
    return counts.join(grouped[[*METHODS, *DIAGNOSTICS, *BOUNDS]].mean())


def reduction(a, ref):
    return 1 - a.mean() / ref.mean() if len(ref) and ref.mean() > 0 else np.nan


def recovery(a, dense, snapshot):
    """All vectors have one row per scored gene in exactly the same order."""
    if not (len(a) == len(dense) == len(snapshot)):
        raise ValueError("Unpaired gene scores")
    wins = int((a < snapshot).sum())
    dense_gain = reduction(dense, snapshot)
    ratio = a.mean() / dense.mean() if len(dense) and dense.mean() > 0 else np.nan
    recovered = (
        (snapshot.mean() - a.mean()) / (snapshot.mean() - dense.mean())
        if len(dense) and snapshot.mean() > dense.mean()
        else np.nan
    )
    if len(a) != 30 or not np.isfinite(dense_gain) or dense_gain < 0.05:
        decision = "inconclusive"
    elif wins >= 18 and recovered >= 0.80 and ratio <= 1.02:
        decision = "pass"
    else:
        decision = "miss"
    return {
        "dense_gain": dense_gain,
        "anchor_gain": reduction(a, snapshot),
        "recovery": recovered,
        "ratio": ratio,
        "wins_snapshot": wins,
        "decision": decision,
    }


def timing(df):
    if len(df) != 30:
        return "inconclusive"
    passed = all(
        reduction(df.anchor, df[key]) >= 0.02 and (df.anchor < df[key]).sum() >= 18
        for key in ("wide", "close")
    )
    return "pass" if passed and df.anchor.mean() < df.recent4.mean() else "miss"


def paired_upper(df, groups):
    """Resample connected gene groups without breaking the pairing of forecasts."""
    if df.empty:
        return 0, np.nan
    labels = pd.factorize(np.asarray([groups[g] for g in df.index]))[0]
    count = int(labels.max() + 1)
    samples = np.random.default_rng(3013007).integers(count, size=(10000, count))
    a = np.bincount(labels, weights=df.anchor)[samples].sum(axis=1)
    d = np.bincount(labels, weights=df.dense)[samples].sum(axis=1)
    return count, np.percentile(a / d, 95) if (d > 0).all() else np.nan


def decisions(df, groups):
    raw = recovery(df.anchor, df.dense, df.snapshot)
    calibrated = recovery(df.cal_anchor, df.cal_dense, df.cal_snapshot)
    blocks, upper = paired_upper(df, groups)
    if raw["decision"] == "inconclusive":
        robust = "inconclusive"
    elif raw["decision"] == calibrated["decision"] == "pass" and upper <= 1.02:
        robust = "pass"
    else:
        robust = "miss"
    return {
        **raw,
        **{f"cal_{k}": v for k, v in calibrated.items()},
        "date_blocks": blocks,
        "ratio_upper95": upper,
        "robust": robust,
        "timing": timing(df),
    }


def summarize(records, windows, calibration):
    if set(records.case) != set(CASES) or records.duplicated(["movie", "case"]).any():
        raise ValueError("Incomplete or duplicated observations")
    names = set(windows.loc[windows.status.eq("held"), "movie"])
    groups = connected(records[records.case.eq("four")])
    decisions_all, genes, retention, scores, coverage = [], [], [], [], []
    for case, (lead, common) in CASES.items():
        frame = records[records.case.eq(case)]
        if set(frame.movie) != names:
            raise ValueError("Missing test movie")
        all_genes = by_gene(frame)
        valid = all_genes[all_genes.scored.gt(0)]
        meta = {"case": case, "lead": lead, "common": common}
        genes.append(all_genes.reset_index().assign(**meta))
        retention.append(
            {
                **meta,
                "genes": len(all_genes),
                "genes_scored": len(valid),
                **all_genes[["movies", "movies_scored", *COUNTS]].sum().to_dict(),
                "retained": all_genes.scored.sum() / all_genes.forecast_n.sum(),
                **all_genes[BOUNDS].mean().to_dict(),
            }
        )
        if not common:
            decisions_all.append({**meta, **decisions(valid, groups)})
        for model in METHODS:
            baseline = valid.cal_anchor if model.startswith("cal_") else valid.anchor
            scores.append(
                {
                    **meta,
                    "method": model,
                    "mae": valid[model].mean(),
                    "anchor_reduction": reduction(baseline, valid[model]),
                    "anchor_wins": int((baseline < valid[model]).sum()),
                }
            )
        for row in calibration[calibration.lead.eq(lead)].itertuples():
            key = row.method
            coverage.append(
                {
                    **meta,
                    "method": key,
                    "radius80": row.radius80,
                    "coverage": valid[f"{key}_coverage"].mean(),
                    "bias": valid[f"{key}_bias"].mean(),
                    "mae": valid[key].mean(),
                    "calibrated_mae": valid[f"cal_{key}"].mean(),
                }
            )
    return {
        "movies": records,
        "genes": pd.concat(genes, ignore_index=True),
        "windows": windows,
        "retention": pd.DataFrame(retention),
        "decision": pd.DataFrame(decisions_all),
        "summary": pd.DataFrame(scores),
        "coverage": pd.DataFrame(coverage),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=night_epic.DEFAULT)
    parser.add_argument("--out", type=Path, default=Path("runs/night/anchor-score"))
    args = parser.parse_args()
    data = anchor.prepare(args.data)
    pred, tables = anchor.run(data)
    records, windows = resolve(args.data, data, pred, tables)
    metrics = summarize(records, windows, tables["calibration"])
    args.out.mkdir(parents=True, exist_ok=True)
    for key, df in metrics.items():
        df.to_csv(args.out / f"{key}.csv", index=False, float_format="%.8f")
    print(metrics["decision"].to_string(index=False))
    print(metrics["retention"].to_string(index=False))


if __name__ == "__main__":
    main()
