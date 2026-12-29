"""Compare frozen EPIC revisit plans on initially lower and later bright nuclei."""

import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_epic
from . import night_revisit as r
from . import night_revisit_score as prior

REFERENCE = Path("results/night/revisit-score/movies.csv")
ORIGINAL = ("none", "all", "random", *r.CANDIDATES)
NEW = "lower_contrast"
MATCHED = "lower_random"  # Post hoc, restricted to the same initially lower pool.
TOTALS = ["scored", "selected", "obtained"]


def top_quarter(signal, ids):
    """Select exactly floor(M / 4) finite values, breaking ties by name."""
    ok = np.flatnonzero(np.isfinite(signal))
    order = ok[np.lexsort((ids[ok], -signal[ok]))]
    k = len(order) // 4
    mask = np.zeros(len(signal), bool)
    mask[order[:k]] = True
    split_tie = k > 0 and signal[order[k - 1]] == signal[order[k]]
    return mask, bool(split_tie)


def plans(field, order):
    """The budget and every priority depend only on the locked starting frame."""
    n = len(field.ids)
    k = n // 4
    if (
        not k
        or len(np.unique(field.ids)) != n
        or not np.isfinite(field.start).all()
        or set(order) != set(r.CANDIDATES)
    ):
        raise ValueError("Invalid starting frame or policy roster")
    picks = {"none": np.zeros(n, bool), "all": np.ones(n, bool)}
    for method, ranking in order.items():
        if not np.array_equal(np.sort(ranking), np.arange(n)):
            raise ValueError("Expected a complete priority order")
        picks[method] = np.zeros(n, bool)
        picks[method][ranking[:k]] = True
    high, _ = top_quarter(field.start, field.ids)
    if not np.array_equal(picks["bright"], high):
        raise ValueError("Initial bright group differs from the locked ranking")
    eligible = order["contrast"][~high[order["contrast"]]]
    picks[NEW] = np.zeros(n, bool)
    picks[NEW][eligible[:k]] = True
    return picks


def forecasts(field, initial, picks, models, repeat):
    """Unavailable repeats consume their slots and leave the forecast unchanged."""
    return {
        method: r.update(models, initial, field.x, np.where(use, repeat, np.nan))
        for method, use in picks.items()
    }


def score_movie(field, picks, predictions, repeat, truth):
    """Aggregate actual errors and the exact expected error of uniform sampling."""
    n = len(field.ids)
    k = n // 4
    low = ~picks["bright"]
    valid = np.isfinite(truth)
    obtained = np.isfinite(repeat)
    high, final_tie = top_quarter(truth, field.ids)
    _, initial_tie = top_quarter(field.start, field.ids)
    groups = {"all": valid, "lower": low & valid, "entrants": low & high}
    key = {"movie": field.movie, "gene": field.gene}
    coverage = {
        **key,
        "start_n": n,
        "start_high": int((~low).sum()),
        "lower_start": int(low.sum()),
        "scored": int(valid.sum()),
        "lower_scored": int(groups["lower"].sum()),
        "final_high": int(high.sum()),
        "entrants": int(groups["entrants"].sum()),
        "initial_tie": initial_tie,
        "final_tie": final_tie,
    }
    errors = {
        method: np.abs(forecast - truth) for method, forecast in predictions.items()
    }
    # The update uses only the measured nucleus. Average losses, never predictions.
    probabilities = {"random": np.full(n, k / n), MATCHED: low * (k / low.sum())}
    for method, p in probabilities.items():
        errors[method] = (1 - p) * errors["none"] + p * errors["all"]
    attempted, rows = [], []
    for method, selected in {**picks, **probabilities}.items():
        attempted.append(
            {
                **key,
                "method": method,
                "attempted": k if method in probabilities else int(selected.sum()),
                "available": float(selected[obtained].sum()),
                "lower_attempted": float(selected[low].sum()),
                "lower_available": float(selected[low & obtained].sum()),
            }
        )
        for name, mask in groups.items():
            count = int(mask.sum())
            selected_n = float(selected[mask].sum())
            rows.append(
                {
                    **key,
                    "group": name,
                    "method": method,
                    "scored": count,
                    "selected": selected_n,
                    "obtained": float(selected[mask & obtained].sum()),
                    "share": selected_n / count if count else np.nan,
                    "mae": errors[method][mask].mean() if count else np.nan,
                }
            )
    return coverage, attempted, rows


def resolve(archive, decisions, models):
    # Finalize every choice before opening the repeat and outcome frames.
    masks = {name: plans(m, order) for name, (m, _, order) in decisions.items()}
    coverage, attempts, movies = [], [], []
    with zipfile.ZipFile(archive) as data:
        for name, (field, initial, _) in decisions.items():
            raw = data.read("CD" + name + ".csv")
            repeat = r.reading(field, raw, 2)
            pred = forecasts(field, initial, masks[name], models, repeat)
            truth = r.reading(field, raw, 4)
            info, tried, rows = score_movie(field, masks[name], pred, repeat, truth)
            coverage.append(info)
            attempts.extend(tried)
            movies.extend(rows)
    return pd.DataFrame(coverage), pd.DataFrame(attempts), pd.DataFrame(movies)


def verify(coverage, attempts, movies, reference=REFERENCE):
    old = pd.read_csv(reference)
    key = ["movie", "gene"]
    old = old[old.budget.eq(25)].set_index(key).sort_index()
    all_cells = movies[movies.group.eq("all")]
    new = all_cells.pivot(index=key, columns="method", values="mae")
    new = new.join(coverage.set_index(key)[["start_n", "scored"]])
    attempted = attempts[attempts.method.eq("learned")].set_index(key)
    selected = all_cells[all_cells.method.eq("learned")].set_index(key).selected
    new = new.join(attempted[["attempted", "available"]]).assign(
        selected_scored=selected
    )
    cols = [*ORIGINAL, "start_n", "scored", "attempted", "available", "selected_scored"]
    new = new.sort_index()
    if not old.index.equals(new.index) or not np.allclose(
        old[cols], new[cols], atol=5.1e-9, rtol=0, equal_nan=True
    ):
        raise ValueError("The original quarter-budget scores or counts changed")


def summarize(movies):
    if (
        movies.duplicated(["movie", "group", "method"]).any()
        or movies.mae.notna().ne(movies.scored.gt(0)).any()
        or movies.share.notna().ne(movies.scored.gt(0)).any()
    ):
        raise ValueError("Missing error, selection rate or duplicated result")
    index = ["group", "method"]
    by_gene = movies.groupby([*index, "gene"])
    genes = by_gene[TOTALS].sum()
    genes["movies"] = by_gene.size()
    genes["movies_scored"] = by_gene.mae.count()
    genes = genes.join(by_gene[["share", "mae"]].mean()).reset_index()
    for_control = genes.pivot(index=["group", "gene"], columns="method", values="mae")
    genes = genes.join(for_control.random.rename("random_mae"), on=["group", "gene"])
    genes["wins_random"] = genes.mae < genes.random_mae
    grouped = genes.groupby(index)
    summary = grouped[[*TOTALS, "movies", "movies_scored", "wins_random"]].sum()
    summary["genes"] = grouped.size()
    summary["genes_scored"] = grouped.mae.count()
    summary["movies_empty"] = summary.movies - summary.movies_scored
    summary["genes_empty"] = summary.genes - summary.genes_scored
    summary = summary.join(grouped[["share", "mae"]].mean())
    return genes.drop(columns=["random_mae", "wins_random"]), summary.reset_index()


def decision(summary):
    entrant = summary[summary.group.eq("entrants")].set_index("method")
    overall = summary[summary.group.eq("all")].set_index("method")
    base = entrant.loc["none", "mae"]
    score = entrant.loc[NEW, "mae"]
    ref = overall.loc["bright", "mae"]
    n = entrant.loc[NEW, "genes_scored"]
    wins = entrant.loc[NEW, "wins_random"]
    uniform = (entrant.loc["random", "mae"] - score) / base if base > 0 else np.nan
    bright = (entrant.loc["bright", "mae"] - score) / base if base > 0 else np.nan
    overall_score = overall.loc[NEW, "mae"]
    excess = overall_score / ref - 1 if ref > 0 else np.nan
    # Compare on the original error scale, including the exact 1% boundary.
    passed = (
        score <= entrant.loc["random", "mae"] - 0.01 * base
        and score <= entrant.loc["bright", "mae"] - 0.01 * base
        and 2 * wins > n
    )
    return pd.DataFrame(
        [
            {
                "method": NEW,
                "gain_over_random": uniform,
                "gain_over_bright": bright,
                "genes_scored": n,
                "wins_random": wins,
                "entrant_test": ("pass" if passed else "miss")
                if n and np.isfinite([uniform, bright]).all()
                else "inconclusive",
                "overall_excess": excess,
                "close_overall": ("pass" if overall_score <= 1.01 * ref else "miss")
                if np.isfinite(excess)
                else "inconclusive",
            }
        ]
    )


def sensitivity(genes):
    """Post hoc checks. These comparisons do not feed either planned decision."""
    entrants = genes[genes.group.eq("entrants")]
    table = entrants.pivot(index="gene", columns="method", values="mae")
    table = table.loc[table[NEW].notna()]
    rows = []
    for omitted in [None, *table.index]:
        keep = table if omitted is None else table.drop(index=omitted)
        mean = keep.mean()
        row = {
            "omitted": "(none)" if omitted is None else omitted,
            "genes_scored": len(keep),
            "none": mean["none"],
            NEW: mean[NEW],
        }
        for method in ("random", MATCHED):
            row[method] = mean[method]
            row[f"gain_over_{method}"] = (
                (mean[method] - mean[NEW]) / mean["none"]
                if mean["none"] > 0
                else np.nan
            )
            row[f"wins_{method}"] = int((keep[NEW] < keep[method]).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def run(path):
    decisions, models = prior.check(r.prepare(path), prior.LOCK)
    coverage, attempts, movies = resolve(path, decisions, models)
    verify(coverage, attempts, movies)
    genes, summary = summarize(movies)
    return {
        "coverage": coverage,
        "attempts": attempts,
        "movies": movies,
        "genes": genes,
        "summary": summary,
        "decision": decision(summary),
        "posthoc": sensitivity(genes),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=night_epic.DEFAULT)
    parser.add_argument("--out", type=Path, default=Path("runs/night/dim"))
    args = parser.parse_args()
    tables = run(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(args.out / (name + ".csv"), index=False, float_format="%.8f")
    print(tables["summary"].to_string(index=False))
    print(tables["decision"].to_string(index=False))


if __name__ == "__main__":
    main()
