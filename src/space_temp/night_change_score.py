"""Resolve temporal differences and compare recorded changes across EPIC embryos."""

import argparse
import itertools
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import night_atlas as atlas
from . import night_change as change
from . import night_epic

LOCK = Path("results/night/change")
CONTROLS = ("summary", "sorted", "scrambled")


def rho(x, y):
    a, b = change.centered(x), change.centered(y)
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return a @ b / den if den else 0.0


def dates(row):
    return {s for s in atlas.exposure(row) if s.startswith("date:")}


def evaluate(frame, y):
    """Keep both early and late data from the same continuously named cells."""
    change_score = y[:, 1] - y[:, 0]
    # Integer and midrank differences preserve ties exactly before scaling.
    rank_score = rankdata(y[:, 1]) - rankdata(y[:, 0])
    rows = []
    for mode, pred in frame.items():
        rows.append(
            {
                "method": mode,
                "change": rho(pred, change_score),
                "change_in_rank": rho(pred, rank_score),
                "late_level": rho(pred, y[:, 1]),
            }
        )
    return rows


def records(data, outputs, target):
    rows = []
    paired = []
    by_name = {r.movie: r for r in data.roster.itertuples()}
    coverage = []
    for name, df in outputs.items():
        m = data.movies[name]
        if not np.array_equal(m.ids, df.index):
            raise ValueError("Forecast and label identity mismatch")
        labels = target[name]
        valid = np.isfinite(labels).all(1)
        info = {
            "movie": name,
            "gene": m.gene,
            "n": int(valid.sum()),
            "forecasts": len(df),
        }
        coverage.append(info)
        if valid.sum() >= change.MINIMUM:
            rows.extend([{**info, **r} for r in evaluate(df.loc[valid], labels[valid])])
    for a, b in itertools.permutations(sorted(outputs), 2):
        left, right = data.movies[a], data.movies[b]
        if left.gene != right.gene:
            continue
        # Only the B movie contributes future labels.
        idx = outputs[a].index.get_indexer(right.ids)
        keep = (idx >= 0) & np.isfinite(target[b]).all(axis=1)
        cross = dates(by_name[a]).isdisjoint(dates(by_name[b]))
        keys = {
            "from_movie": a,
            "to_movie": b,
            "gene": left.gene,
            "disjoint_dates": cross,
            "n": int(keep.sum()),
        }
        if keep.sum() < change.MINIMUM:
            paired.append(keys)
            continue
        pred = outputs[a].iloc[idx[keep]]
        for r in evaluate(pred, target[b][keep]):
            paired.append({**keys, **r})
    return pd.DataFrame(coverage), pd.DataFrame(rows), pd.DataFrame(paired)


def summarize(rows):
    keys = ["change", "change_in_rank", "late_level"]
    genes = rows.groupby(["gene", "method"])[keys].mean().reset_index()
    avg = genes.groupby("method")[keys].mean()
    wide = genes.pivot(index="gene", columns="method", values="change")
    diff = wide.apply(lambda col: wide.ordered - col)
    avg["genes"] = len(wide)
    avg["ordered_gain"] = diff.mean()
    avg["ordered_wins"] = (diff > 0).sum()
    if len(wide) > 1:
        loo = (diff.sum() - diff) / (len(wide) - 1)
        avg["min_omit"] = loo.min()
        avg["max_omit"] = loo.max()
    return genes, avg.reset_index()


def decisions(averages):
    a = averages.set_index("method")
    complete = bool((a.genes == 30).all())
    primary = (
        complete
        and a.loc["ordered", "change"] >= 0.10
        and a.loc["current", "ordered_gain"] >= 0.030
        and a.loc["current", "ordered_wins"] > 15
    )
    timing = primary and all(
        a.loc[c, "ordered_gain"] >= 0.020
        and a.loc[c, "change_in_rank"] < a.loc["ordered", "change_in_rank"]
        for c in CONTROLS
    )
    return pd.DataFrame(
        [{"complete": complete, "primary": bool(primary), "chronology": bool(timing)}]
    )


def run(path, lock):
    data, outputs, rebuilt = change.freeze(path)
    for name, table in rebuilt.items():
        archived = (lock / f"{name}.csv").read_bytes()
        if table.to_csv(index=False).encode() != archived:
            raise ValueError(f"Cannot verify {name}. Do not resolve changes.")
    with zipfile.ZipFile(path) as archive:
        target = {
            name: change.future(data.movies[name], archive.read("CD" + name + ".csv"))
            for name in outputs
        }
    coverage, rows, paired = records(data, outputs, target)
    genes, avg = summarize(rows)
    other = []
    for tag, slc in [
        ("all", paired),
        ("distinct_dates", paired[paired.disjoint_dates]),
    ]:
        valid = slc[slc.n.ge(change.MINIMUM)]
        if len(valid):
            _, v = summarize(valid)
            other.append(
                v.assign(
                    subset=tag,
                    pairs=len(valid[["from_movie", "to_movie"]].drop_duplicates()),
                )
            )
    return {
        "summary": avg,
        "genes": genes,
        "movies": rows,
        "coverage": coverage,
        "decision": decisions(avg),
        "pairs": paired,
        "replication": pd.concat(other, ignore_index=True),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=night_epic.DEFAULT)
    p.add_argument("--locks", type=Path, default=LOCK)
    p.add_argument("--out", type=Path, default=Path("runs/night/change-score"))
    args = p.parse_args()
    frames = run(args.data, args.locks)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, df in frames.items():
        df.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    print(frames["summary"].round(5).to_string(index=False))
    print(frames["decision"])


if __name__ == "__main__":
    main()
