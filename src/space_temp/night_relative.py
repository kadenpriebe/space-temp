"""Test whether within-movie coordinates preserve a geometry correction across movies."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri

from . import night_curvature as curve
from . import night_reliability as cohort
from . import night_time

PRIMARY = "relative"
GEOMETRY = cohort.GEOMETRY


def local(frame):
    """Every observed track contributes to its own movie's empirical distribution."""
    if "future" in frame or not np.isfinite(frame[GEOMETRY].values).all():
        raise ValueError("Expected observed geometry and no outcomes")
    out = frame.copy()
    for key in GEOMETRY:
        g = frame.groupby("movie")[key]
        out["rank_" + key] = ndtri((g.rank() - 0.5) / g.transform("size"))
        sd = g.transform("std", ddof=0)
        out["z_" + key] = (out[key] - g.transform("mean")) / sd.where(sd > 0, 1)
    return out


def prepare(frame):
    observed = local(frame.drop(columns="future"))
    return observed.assign(future=frame.future)


def change(frame, prefixes):
    out = frame.copy()
    for field, tag in zip(GEOMETRY, prefixes, strict=True):
        out[field] = frame[tag + field]
    return out


def estimates(train, query):
    base = curve.estimates(train, query)
    out = {k: base[k] for k in ["two", "persistence", "two_geometry", curve.PRIMARY]}
    for name, scale in [
        (PRIMARY, ("rank_", "rank_")),
        ("rank_depth", ("rank_", "")),
        ("rank_spacing", ("", "rank_")),
        ("z", ("z_", "z_")),
    ]:
        result = curve.estimates(change(train, scale), change(query, scale))
        out[name] = result[curve.PRIMARY]
        if name == PRIMARY:
            out["linear_relative"] = result["two_geometry"]
            out["shuffled_relative"] = result["shuffled"]
    capped = query.copy()
    for field in GEOMETRY:
        capped[field] = query[field].clip(train[field].min(), train[field].max())
    out["capped"] = curve.estimates(train, capped)[curve.PRIMARY]
    return out


def check(folds, folder, primary=PRIMARY):
    cohort.verify(folds, folder, primary)
    previous = pd.read_csv(folder / "curvature/folds.csv")

    def original(f):
        return (
            f.loc[f.model.eq(curve.PRIMARY)]
            .set_index(["split", "movie"])
            .mae.sort_index()
        )

    a, b = original(previous), original(folds)
    if not a.index.equals(b.index) or not np.allclose(a, b, atol=5.1e-9, rtol=0):
        raise ValueError("Raw geometry forecasts have changed")


def decisions(summary):
    scores = summary.pivot(
        index=["evaluation", "weight"], columns="model", values="mae"
    )
    primary = all(
        scores.loc[(s, "movie"), PRIMARY] <= limit
        for s, limit in night_time.LIMITS.items()
    )
    extra = scores.loc["ablation_all"]
    if set(extra.index) != {"prefix", "date", "retained"}:
        raise ValueError("Missing transfer weight")
    return {
        "original": primary,
        "transfer": bool(
            (extra[PRIMARY] < extra[[curve.PRIMARY, "two"]].min(axis=1)).all()
        ),
        "also_beats_current": bool((extra[PRIMARY] < extra.persistence).all()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", type=Path, default=Path("data/tracks"))
    p.add_argument("--data", type=Path, default=Path("data/perturbations"))
    p.add_argument("--out", type=Path, default=Path("runs/night/relative"))
    args = p.parse_args()
    frame = prepare(cohort.read(args.training, args.data))
    folds = cohort.folds(frame, estimates)
    check(folds, Path("results/night"))
    summary = cohort.summary(folds)
    print(
        summary.pivot(index="model", columns=["evaluation", "weight"], values="mae")
        .round(6)
        .to_string()
    )
    flags = decisions(summary)
    print(flags)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, df in (
        ("folds", folds),
        ("summary", summary),
        ("decision", pd.DataFrame([flags])),
    ):
        df.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
