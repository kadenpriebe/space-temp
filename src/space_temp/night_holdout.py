"""Score the locked forecasts and keep later losses in the denominator audit."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_freeze as lock
from .temporal import perturbations as movies

PRIMARY = ("ablation", "ablation_palbociclib")
STATUSES = (
    "ok",
    "ended_or_missing_link",
    "division_or_branch",
    "merged",
    "missing_target",
)
METRICS = lock.MODELS + ["shuffled_start"]


def open_after_check(frame, data, manifest):
    expected = pd.read_csv(manifest)
    if not lock.fingerprint(frame).equals(expected):
        raise ValueError(
            "Predictions do not match the lock. Resolve before reading outcomes."
        )
    rows = [
        r
        for name in sorted(movies.RECORDINGS)
        for r in movies.resolve_outcomes(data / name)
    ]
    outcomes = pd.DataFrame(rows)
    return align(frame, outcomes)


def align(frame, outcomes):
    joined = frame.merge(
        outcomes,
        on=["movie", "track"],
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError("Every forecast must have one outcome or reason for loss")
    if not joined.status.isin(STATUSES).all():
        raise ValueError("Unknown outcome status")
    if not np.array_equal(np.isfinite(joined.future), joined.status.eq("ok")):
        raise ValueError("Outcome missingness does not match follow-up status")
    return joined.drop(columns="_merge")


def one_movie(group):
    statuses = group.status.value_counts()
    keep = group.status.eq("ok")
    observed = group.loc[keep]
    counts = {key: int(statuses.get(key, 0)) for key in STATUSES}
    record = {"forecasts": len(group), **counts}
    radius = (group.two - group.persistence).abs()
    abs_err = observed[lock.MODELS].sub(observed.future, axis=0).abs()
    gain = abs_err.persistence - abs_err.two
    uncertainty = radius[~keep].sum()
    record.update(
        lower=(gain.sum() - uncertainty) / len(group),
        upper=(gain.sum() + uncertainty) / len(group),
    )
    record.update(abs_err.mean().to_dict())
    # Uniform permutation expectation. Start signals of lost tracks stay in the pool.
    if len(observed):
        control = (
            observed.persistence.to_numpy()[:, None] + group.start.to_numpy()[None, :]
        ) / 2
        record["shuffled_start"] = np.abs(
            control - observed.future.to_numpy()[:, None]
        ).mean()
    else:
        record["shuffled_start"] = np.nan
    return record


def tables(frame):
    records = []
    for (movie, code, condition), group in frame.groupby(
        ["movie", "acquisition", "condition"]
    ):
        session = "rnd423" if code == "rnd432" else code
        records.append(
            dict(
                movie=movie,
                acquisition=code,
                session=session,
                condition=condition,
                **one_movie(group),
            )
        )
    by_movie = pd.DataFrame(records)
    primary = by_movie.condition.isin(PRIMARY)
    rows = []
    for group_name, subset, unit in [
        ("primary", by_movie[primary], "acquisition"),
        ("by_session", by_movie[primary], "session"),
        ("WKS220", by_movie[~primary], "acquisition"),
        *((name, sub, "acquisition") for name, sub in by_movie.groupby("condition")),
    ]:
        if subset.empty:
            continue
        scored = subset[subset.ok > 0]
        # Equal weight to movies within code, then to codes. Track counts are descriptive.
        losses = scored.groupby(unit)[METRICS].mean().mean()
        bounds = subset.groupby(unit)[["lower", "upper"]].mean().mean()
        rows.append(
            dict(
                group=group_name,
                groups=scored[unit].nunique(),
                movies=len(scored),
                forecasts=subset.forecasts.sum(),
                retained=subset.ok.sum(),
                movie_wins=int((scored.two < scored.persistence).sum()),
                **losses.to_dict(),
                gain=losses.persistence - losses.two,
                **bounds.to_dict(),
            )
        )
    return by_movie, pd.DataFrame(rows)


def decision(summary):
    tab = summary.set_index("group")
    if (
        not {"primary", *PRIMARY}.issubset(tab.index)
        or (tab.loc[list(PRIMARY), "groups"] == 0).any()
    ):
        return "incomplete"
    ref = tab.loc["primary", "persistence"]
    if ref <= 0:
        return "undefined"
    if (tab.loc[list(PRIMARY), "gain"] > 0).all() and tab.loc[
        "primary", "two"
    ] <= 0.95 * ref:
        return "pass"
    return "miss"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", type=Path, default=Path("data/tracks"))
    p.add_argument("--data", type=Path, default=Path("data/perturbations"))
    p.add_argument(
        "--lock", type=Path, default=Path("results/night/frozen/predictions.csv")
    )
    p.add_argument("--out", type=Path, default=Path("runs/night/holdout"))
    args = p.parse_args()
    estimates = lock.forecasts(args.training, args.data)
    frame = open_after_check(estimates, args.data, args.lock)
    by_movie, summary = tables(frame)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, t in (("movies", by_movie), ("summary", summary)):
        t.to_csv(args.out / (name + ".csv"), index=False, float_format="%.8f")
    print(summary.round(5).to_string(index=False))
    print("Primary test", decision(summary))


if __name__ == "__main__":
    main()
