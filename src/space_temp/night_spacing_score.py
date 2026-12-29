"""Score equal-budget EPIC schedules only after reproducing both prediction locks."""

import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_atlas as atlas
from . import night_epic
from . import night_spacing as spacing
from .night_atlas_score import connected

LOCK = Path("results/night/spacing")
# Each row specifies the scoring lead, training lead and common-survivor filter.
CASES = {
    "four": (4, 4, False),
    "eight": (8, 8, False),
    "four_common": (4, 4, True),
    "eight_common": (8, 8, True),
    "transfer": (8, 4, False),
}
COUNTS = [
    "cutoff_n",
    "history5",
    "forecast_n",
    "continuous",
    "nonfinite",
    "excluded_other_lead",
    "scored",
]
METHODS = list(spacing.METHODS)
CLOSE = "moments_close"
WIDE = "moments_wide"
PRIMARY = {
    "close": (CLOSE, WIDE),
    "wide": (WIDE, CLOSE),
    "order_scrambled": ("ordered_wide", "scrambled_wide"),
    "order_moments": ("ordered_wide", WIDE),
}
DIAGNOSTICS = (
    *(
        (f"close_{other}", CLOSE, other)
        for other in (
            "carry",
            "moments_snapshot",
            "mean_close",
            "moments_intermediate",
            "moments_all",
        )
    ),
    ("close_pair4", CLOSE, "moments_pair4"),
    ("wide_pair16", WIDE, "moments_pair16"),
    ("wide_recent", WIDE, "moments_recent"),
    ("wide_early", WIDE, "moments_early"),
    ("recent_early", "moments_recent", "moments_early"),
    ("average_spacing", "mean_close", "mean_wide"),
    ("close_order", "ordered_close", "scrambled_close"),
    ("close_in_order", "ordered_close", CLOSE),
)


def verify(data, predictions, folder=LOCK):
    """Do not resolve even the known four-frame test without both published seals."""
    for name, frame in spacing.locks(data, predictions).items():
        if (folder / f"{name}.csv").read_text() != frame.to_csv(index=False):
            raise ValueError(f"Forecast lock mismatch in {name}")


def errors(pred, outcome, other=None):
    """Mean prediction errors on a common set, plus bounds for absent outcomes."""
    y = outcome.y
    if len(pred) != len(y) or np.any(~outcome.continuous & np.isfinite(y)):
        raise ValueError("Invalid tracking mask")
    valid = np.isfinite(y)
    ok = valid.copy()
    if other is not None:
        ok &= np.isfinite(other.y)
    estimates = pred[METHODS].to_numpy()
    if not np.isfinite(estimates).all():
        raise ValueError("Nonfinite prediction")
    err = np.abs(estimates[ok] - y[ok, None])
    means = err.mean(axis=0) if ok.any() else np.full(len(METHODS), np.nan)
    # The change in absolute error is bounded by the distance between forecasts.
    observed = (err[:, METHODS.index(WIDE)] - err[:, METHODS.index(CLOSE)]).sum()
    radius = np.abs(pred[WIDE].to_numpy() - pred[CLOSE].to_numpy())[~ok].sum()
    return {
        "forecast_n": len(y),
        "continuous": int(outcome.continuous.sum()),
        "nonfinite": int((outcome.continuous & ~valid).sum()),
        "excluded_other_lead": int((valid & ~ok).sum()),
        "scored": int(ok.sum()),
        "retained": ok.mean(),
        "gain_low": (observed - radius) / len(y),
        "gain_high": (observed + radius) / len(y),
        **dict(zip(METHODS, means, strict=True)),
    }


def resolve(path, data, predictions, folder=LOCK):
    """Open follow-up only after checking the entire set of locked forecasts."""
    verify(data, predictions, folder)
    _, held = atlas.split(data.roster)
    info = data.roster.set_index("movie")
    history = data.history.set_index("movie")
    records = []
    with zipfile.ZipFile(path) as archive:
        for name in held:
            m = data.movies[name]
            pred = {h: df[df.movie.eq(name)] for h, df in predictions.items()}
            if any(not np.array_equal(df.nucleus, m.ids) for df in pred.values()):
                raise ValueError("Mismatched nuclei")
            future = spacing.outcomes(m, archive.read(f"CD{name}.csv"))
            row = info.loc[name]
            for case, (lead, source, common) in CASES.items():
                records.append(
                    {
                        "case": case,
                        "lead": lead,
                        "training_lead": source,
                        "common": common,
                        "movie": name,
                        "gene": m.gene,
                        "date": str(row.date),
                        "fusion": row.fusion,
                        "cutoff_n": history.loc[name, "cutoff_n"],
                        "history5": history.loc[name, "history5"],
                        **errors(
                            pred[source],
                            future[lead],
                            future[8 if lead == 4 else 4] if common else None,
                        ),
                    }
                )
    return pd.DataFrame(records)


def by_gene(frame):
    groups = frame.groupby("gene")
    counts = groups[COUNTS].sum()
    counts["movies"] = groups.size()
    counts["movies_scored"] = groups.scored.agg(lambda vals: int((vals > 0).sum()))
    counts["retained"] = counts.scored / counts.forecast_n
    # Missing scores drop out of the movie mean. Bounds include every movie.
    return counts.join(groups[[*METHODS, "gain_low", "gain_high"]].mean())


def comparison(genes, groups, method, reference, primary):
    accepted = genes.scored.gt(0)
    valid = genes[accepted]
    if valid.empty:
        return {
            "method": method,
            "reference": reference,
            "genes": 0,
            "wins": 0,
            "ties": 0,
            "date_blocks": 0,
            **dict.fromkeys(
                [
                    "mae",
                    "reference_mae",
                    "reduction",
                    "median_gain",
                    "omit_min",
                    "omit_max",
                    "resample_low",
                    "resample_high",
                ],
                np.nan,
            ),
            "result": "inconclusive" if primary else "diagnostic",
        }
    a = valid[method].to_numpy(float)
    b = valid[reference].to_numpy(float)
    n = len(a)
    wins = int((a < b).sum())
    total = b.sum()
    reduction = 1 - a.sum() / total if total > 0 else np.nan
    omit = total - b
    leave = 1 - (a.sum() - a)[omit > 0] / omit[omit > 0]
    # Follow the previous challenge in grouping genes connected by acquisition dates.
    idx = pd.factorize(np.asarray([groups[g] for g in valid.index]))[0]
    blocks = int(idx.max() + 1)
    rng = np.random.default_rng(9900793)
    draws = rng.integers(blocks, size=(10000, blocks))
    den = np.bincount(idx, weights=b)[draws].sum(axis=1)
    num = np.bincount(idx, weights=a)[draws].sum(axis=1)
    positive = den > 0
    sample = 1 - num[positive] / den[positive]
    low, high = np.percentile(sample, [2.5, 97.5]) if len(sample) else (np.nan, np.nan)
    status = "diagnostic"
    if primary:
        status = "pass" if reduction >= 0.02 and wins >= 18 else "miss"
        if n != 30 or n != len(genes) or total <= 0:
            status = "inconclusive"
    return {
        "method": method,
        "reference": reference,
        "genes": n,
        "mae": a.mean(),
        "reference_mae": b.mean(),
        "reduction": reduction,
        "wins": wins,
        "ties": int((a == b).sum()),
        "median_gain": np.median(b - a),
        "omit_min": leave.min() if len(leave) else np.nan,
        "omit_max": leave.max() if len(leave) else np.nan,
        "date_blocks": blocks,
        "resample_low": low,
        "resample_high": high,
        "result": status,
    }


def decisions(contrasts):
    """Do not promote a new schedule or a survivor subgroup to the primary test."""
    frame = contrasts[contrasts.case.isin(["four", "eight"])]
    observed = frame.set_index(["case", "contrast"]).result
    rows = []
    for claim, controls in {
        "close": ["close"],
        "wide": ["wide"],
        "order": ["order_scrambled", "order_moments"],
    }.items():
        row = {"claim": claim}
        for key, cases in [
            ("four", ["four"]),
            ("eight", ["eight"]),
            ("both", ["four", "eight"]),
        ]:
            outcomes = [observed[c, k] for c in cases for k in controls]
            if "inconclusive" in outcomes:
                row[key] = "inconclusive"
            else:
                row[key] = "pass" if all(x == "pass" for x in outcomes) else "miss"
        rows.append(row)
    return pd.DataFrame(rows)


def tables(frame):
    if set(frame.case) != set(CASES) or frame.duplicated(["movie", "case"]).any():
        raise ValueError("Incomplete or duplicated comparisons")
    genes, summary, contrasts, retention = [], [], [], []
    groups = connected(frame[frame.case.eq("four")])
    for case, (lead, source, common) in CASES.items():
        df = frame[frame.case.eq(case)]
        names = set(df.movie)
        if names != set(frame.movie):
            raise ValueError("Inconsistent recordings between comparison arms")
        x = by_gene(df)
        meta = {"case": case, "lead": lead, "training_lead": source, "common": common}
        genes.append(x.reset_index().assign(**meta))
        retention.append(
            {
                **meta,
                "genes": len(x),
                "genes_scored": int((x.scored > 0).sum()),
                **x[["movies", "movies_scored", *COUNTS]].sum().to_dict(),
                "retained": x.scored.sum() / x.forecast_n.sum(),
                "gain_low": x.gain_low.mean(),
                "gain_high": x.gain_high.mean(),
            }
        )
        for method in METHODS:
            summary.append({**meta, "method": method, "mae": x[method].mean()})
        for k, (method, reference) in PRIMARY.items():
            contrasts.append(
                {
                    **meta,
                    "contrast": k,
                    **comparison(
                        x, groups, method, reference, case in ("four", "eight")
                    ),
                }
            )
        for k, method, reference in DIAGNOSTICS:
            contrasts.append(
                {
                    **meta,
                    "contrast": k,
                    **comparison(x, groups, method, reference, False),
                }
            )
    comparisons = pd.DataFrame(contrasts)
    return {
        "movies": frame,
        "genes": pd.concat(genes, ignore_index=True),
        "retention": pd.DataFrame(retention),
        "summary": pd.DataFrame(summary),
        "comparison": comparisons,
        "decision": decisions(comparisons),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=night_epic.DEFAULT)
    p.add_argument("--out", type=Path, default=Path("runs/night/spacing-score"))
    args = p.parse_args()
    data = spacing.prepare(args.data)
    predictions = spacing.forecasts(data)
    result = tables(resolve(args.data, data, predictions))
    args.out.mkdir(exist_ok=True, parents=True)
    for name, frame in result.items():
        frame.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    print(result["retention"].to_string(index=False))
    print(result["decision"].to_string(index=False))


if __name__ == "__main__":
    main()
