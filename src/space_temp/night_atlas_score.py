"""Resolve the unseen-reporter challenge only after matching every frozen prediction."""

import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_atlas_fit as fit
from . import night_epic

LOCK = Path("results/night/atlas")
PRED = [
    "carry",
    "average",
    "mean5",
    *fit.MODES,
    *(m + suffix for m in fit.MODES for suffix in ("_linear", "_neural")),
]
CONTROLS = ["snapshot", "carry", "cell", "two", "scrambled", "average", "mean5"]
RULES = {
    "snapshot": (0.05, 0.60),
    "carry": (0.05, 0.0),
    "cell": (0.02, 0.50),
    "two": (0.02, 0.50),
}


def checked(data, folder=LOCK):
    """Fit or verify on source only. Any change in the result is a hard stop."""
    fit.init(data)
    _, selection = fit.choices(pd.read_csv(folder / "grid.csv"), data)
    if (
        selection.to_csv(index=False, float_format="%.12g")
        != (folder / "selection.csv").read_text()
    ):
        raise ValueError("Unexpected model selection")
    pred = fit.final(data, selection)
    verify(pred, folder / "predictions.csv")
    return pred


def verify(pred, path):
    expected = pd.read_csv(path)
    if not fit.fingerprints(pred).equals(expected):
        raise ValueError("Forecast mismatch before scoring")


def resolve(path, data, folder=LOCK):
    pred = checked(data, folder)
    roster, movies, _ = data
    return observations(path, roster, movies, pred)


def observations(path, roster, movies, pred):
    info = roster.set_index("movie")
    rows = []
    with zipfile.ZipFile(path) as archive:
        for name, subset in pred.groupby("movie"):
            m = movies[name]
            if not np.array_equal(subset.nucleus, m.ids):
                raise ValueError("Nucleus order mismatch")
            y = fit.target(m, archive.read("CD" + name + ".csv"))
            row = info.loc[name]
            stats = errors(subset, y)
            rows.append(
                {
                    "movie": name,
                    "gene": m.gene,
                    "date": str(row.date),
                    "fusion": row.fusion,
                    "cutoff": m.cut,
                    "iqr": m.scale,
                    **stats,
                }
            )
    return pd.DataFrame(rows)


def errors(pred, y):
    ok = np.isfinite(y)
    scores = {"forecast_n": len(ok), "scored": ok.sum(), "retained": ok.mean()}
    for key in PRED:
        scores[key] = (
            np.abs(pred[key].to_numpy()[ok] - y[ok]).mean() if ok.any() else np.nan
        )
    # Bound the absolute error difference for a hypothetical target on every lost cell.
    for key in ["snapshot", "carry", "cell", "two"]:
        delta = np.abs(pred[key].to_numpy() - y) - np.abs(pred.spatial.to_numpy() - y)
        missing = np.abs(pred[key].to_numpy() - pred.spatial.to_numpy())[~ok].sum()
        scores[key + "_low"] = (delta[ok].sum() - missing) / len(ok)
        scores[key + "_high"] = (delta[ok].sum() + missing) / len(ok)
    return scores


def connected(frame):
    """Treat shared recording dates and filename dates as one block for resampling."""
    groups = {gene: gene for gene in frame.gene.unique()}
    exposures = {}
    for row in frame.itertuples():
        dates = {str(row.date)}
        if row.movie[:8].isdigit():
            dates.add(row.movie[:8])
        for date in dates:
            other = exposures.setdefault(date, row.gene)
            old, new = groups[other], groups[row.gene]
            if old != new:
                groups = {k: new if v == old else v for k, v in groups.items()}
    return groups


def by_gene(df):
    scores = df.groupby("gene")[PRED].mean()
    counts = df.groupby("gene").agg(
        movies=("movie", "size"),
        forecast_n=("forecast_n", "sum"),
        scored=("scored", "sum"),
    )
    result = counts.join(scores)
    result["retained"] = result.scored / result.forecast_n
    return result


def compare(data, groups, control):
    x = data[control].to_numpy()
    a = data.spatial.to_numpy()
    if (x <= 0).any() or len(x) < 2:
        raise ValueError("Insufficient data for relative error comparisons")
    reduction = 1 - a.mean() / x.mean()
    wins = int(np.sum(a < x))
    leave = 1 - (a.sum() - a) / (x.sum() - x)
    clusters = pd.factorize(np.asarray([groups[name] for name in data.index]))[0]
    n = int(clusters.max() + 1)
    rng = np.random.default_rng(7819)
    indices = rng.integers(n, size=(10000, n))
    sample = 1 - np.bincount(clusters, weights=a)[indices].sum(1) / np.bincount(
        clusters, weights=x
    )[indices].sum(1)
    low, high = np.percentile(sample, [2.5, 97.5])
    result = "diagnostic"
    if control in RULES:
        bound, rate = RULES[control]
        enough = (
            wins >= rate * len(x)
            if control in ("snapshot", "carry")
            else wins > rate * len(x)
        )
        result = "pass" if reduction >= bound and enough else "miss"
    return {
        "reference": control,
        "genes": len(x),
        "blocks": n,
        "reference_mae": x.mean(),
        "spatial_mae": a.mean(),
        "reduction": reduction,
        "wins": wins,
        "ties": int((x == a).sum()),
        "median_relative": np.median(1 - a / x),
        "median_absolute": np.median(x - a),
        "omit_min": leave.min(),
        "omit_max": leave.max(),
        "resample_low": low,
        "resample_high": high,
        "result": result,
    }


def tables(movies):
    groups = connected(movies)
    genes = by_gene(movies)
    valid = genes.loc[genes.scored.gt(0)]
    summary = pd.DataFrame([compare(valid, groups, c) for c in CONTROLS])
    if len(valid) != len(genes):
        summary.loc[summary.reference.isin(RULES), "result"] = "inconclusive"
    outcomes = summary.set_index("reference").result.to_dict()
    history = all(outcomes[c] == "pass" for c in ("snapshot", "carry"))
    decision = {
        "history": "pass" if history else "miss",
        "spatial": outcomes["cell"],
        "frequency": outcomes["two"],
    }
    if len(valid) != len(genes):
        decision["history"] = "inconclusive"
    decision.update(
        genes=len(valid),
        movies=int((movies.scored > 0).sum()),
        scored=int(movies.scored.sum()),
        forecast_n=int(movies.forecast_n.sum()),
    )
    limits = []
    for c in RULES:
        x = movies.groupby("gene")[[c + "_low", c + "_high"]].mean().mean()
        limits.append((c, x.iloc[0], x.iloc[1]))
    sensitivity = []
    for key, series in {
        "fusion": movies.fusion,
        "recording_year": movies.date.str[:4],
        "replication": np.where(
            movies.gene.map(genes.movies).eq(1), "single", "multiple"
        ),
        "iqr": np.where(
            movies.iqr < movies.iqr.median(), "below median", "at or above median"
        ),
        "retention": np.where(
            movies.retained < movies.retained.median(),
            "below median",
            "at or above median",
        ),
    }.items():
        for val, df in movies.groupby(series):
            sub = by_gene(df).dropna(subset=["spatial"])
            sensitivity.append(
                {
                    "grouping": key,
                    "level": val,
                    "movies": len(df),
                    "genes_scored": len(sub),
                    **sub[PRED].mean().to_dict(),
                }
            )
    return {
        "movies": movies,
        "genes": genes.reset_index(),
        "comparison": summary,
        "bounds": pd.DataFrame(limits, columns=["reference", "gain_low", "gain_high"]),
        "subgroups": pd.DataFrame(sensitivity),
        "summary": valid[PRED].mean().rename_axis("method").reset_index(name="mae"),
        "decision": pd.DataFrame([decision]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=night_epic.DEFAULT)
    p.add_argument("--out", type=Path, default=Path("runs/night/atlas-score"))
    args = p.parse_args()
    outputs = tables(resolve(args.data, fit.prepare(args.data)))
    args.out.mkdir(exist_ok=True, parents=True)
    for key, t in outputs.items():
        t.to_csv(args.out / (key + ".csv"), index=False, float_format="%.8f")
    print(outputs["decision"].to_string(index=False))
    print(outputs["comparison"].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
