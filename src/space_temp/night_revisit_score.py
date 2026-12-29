"""Score precommitted revisit priorities under fixed per-nucleus budgets."""

import argparse
import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_epic
from . import night_revisit as r

LOCK = Path("results/night/revisit/decisions.csv")
METHODS = ["none", "all", "random", *r.CANDIDATES, "misassigned"]


def observed(m, base, orders, nets, new):
    """A decision sees its own attempted readings only, including missingness."""
    results = []
    ideal = r.update(nets, base, m.x, new)
    for budget in r.BUDGETS:
        k = len(m.ids) * budget // 100
        if k < 1:
            raise ValueError("Empty measurement budget")
        row = {"budget": budget, "attempts": k, "none": base, "all": ideal}
        for policy, order in orders.items():
            acquired = np.full(len(base), np.nan)
            selected = order[:k]
            acquired[selected] = new[selected]
            row[policy] = r.update(nets, base, m.x, acquired)
            if policy == "learned":
                ok = selected[np.isfinite(acquired[selected])]
                row["learned_available"] = len(ok)
                row["chosen"] = selected
                # Shift by one in a seeded permutation to avoid accidental fixed points.
                seed = int(hashlib.sha256(m.movie.encode()).hexdigest()[:8], 16)
                perm = np.random.default_rng(seed + budget).permutation(ok)
                acquired[perm] = acquired[np.roll(perm, 1)]
                row["misassigned"] = r.update(nets, base, m.x, acquired)
        results.append(row)
    return results


def losses(m, rows, y):
    ok = np.isfinite(y)
    output = []
    for row in rows:
        metrics = {
            method: np.abs(row[method][ok] - y[ok]).mean() if ok.any() else np.nan
            for method in METHODS
            if method != "random"
        }
        p = row["attempts"] / len(y)
        # Exact expectation of the score, not the score of an averaged forecast.
        metrics["random"] = (1 - p) * metrics["none"] + p * metrics["all"]
        output.append(
            {
                "movie": m.movie,
                "gene": m.gene,
                "budget": row["budget"],
                "start_n": len(y),
                "attempted": row["attempts"],
                "available": row["learned_available"],
                "scored": ok.sum(),
                "selected_scored": ok[row["chosen"]].sum(),
                **metrics,
            }
        )
    return output


def check(data, lock):
    _, digest, decisions, models = r.freeze(data)
    if not digest.equals(pd.read_csv(lock)):
        raise ValueError("Decision or update model mismatch")
    return decisions, models


def resolve(path, data, lock=LOCK):
    decisions, nets = check(data, lock)
    rows = []
    with zipfile.ZipFile(path) as archive:
        for name, (m, base, order) in decisions.items():
            raw = archive.read("CD" + name + ".csv")
            repeat = r.reading(m, raw, 2)
            preds = observed(m, base, order, nets, repeat)
            rows.extend(losses(m, preds, r.reading(m, raw, 4)))
    return pd.DataFrame(rows)


def summarize(movies):
    counts = ["start_n", "attempted", "available", "scored", "selected_scored"]
    group = movies.groupby(["budget", "gene"])
    genes = group[counts].sum().join(group[METHODS].mean()).reset_index()
    genes["random_minus_learned"] = genes.random - genes.learned
    rows = []
    for budget, g in genes.groupby("budget"):
        ok = g.scored.gt(0)
        if not ok.any():
            raise ValueError("No scorable outcomes")
        x = g.loc[ok, METHODS].mean()
        fraction = x["none"] - x["all"]
        gains = g.loc[ok, "random_minus_learned"]
        improvement = (x["random"] - x["learned"]) / x["none"]
        wins = int((gains > 0).sum())
        beat = bool((x["learned"] < x[["bright", "contrast", "coverage"]]).all())
        passed = improvement >= 0.01 and wins >= 0.60 * len(g) and beat
        result = "pass" if passed else "miss"
        if not ok.all():
            result = "inconclusive"
        omit = (gains.sum() - gains) / (len(gains) - 1) if len(gains) > 1 else gains
        rows.append(
            {
                "budget": budget,
                "genes": int(ok.sum()),
                **g[counts].sum().to_dict(),
                **x.to_dict(),
                "over_random_fraction_of_base": improvement,
                "fraction_captured": (x["none"] - x["learned"]) / fraction
                if fraction > 0
                else np.nan,
                "wins_over_random": wins,
                "beats_heuristics": beat,
                "omit_gain_min": omit.min(),
                "omit_gain_max": omit.max(),
                "primary": result if budget == 25 else "diagnostic",
            }
        )
    return {"movies": movies, "genes": genes, "summary": pd.DataFrame(rows)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=night_epic.DEFAULT)
    p.add_argument("--out", type=Path, default=Path("runs/night/revisit-score"))
    args = p.parse_args()
    results = summarize(resolve(args.data, r.prepare(args.data)))
    args.out.mkdir(parents=True, exist_ok=True)
    for key, table in results.items():
        table.to_csv(args.out / (key + ".csv"), index=False, float_format="%.8f")
    print(results["summary"].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
