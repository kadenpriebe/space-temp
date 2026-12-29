"""Does waiting for each protein result improve placement on the external sections?"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from . import external, night_bridge, night_paired, sampling
from . import night_boundary as boundary
from . import night_budget as budget
from .transfer import ranks

NEW = (511000007, 128)
SITES = 15
CONTROLS = ("fixed", "frozen", "shuffled", "targeted")
POLICIES = ("feedback", *CONTROLS, "general", "random")
ARCHIVE = ("general", "targeted")
COLUMNS = ["study", "section", "mask", "repeat", "policy"]
GROUP = ["study", "mask"]


@dataclass(frozen=True)
class Region:
    """An unlabeled task. Target and candidate proteins are never stored here."""

    study: str
    kernel: np.ndarray
    cross: np.ndarray
    prior: np.ndarray
    query: np.ndarray

    def predict(self, idx, values):
        return budget.predict(
            self.study, self.kernel, self.cross, idx, values, self.prior, self.query
        )


def plan(region, policy, purchase, seed):
    """Select and acquire a single plan. Purchase accepts offsets into its pool."""
    k, c = region.kernel, region.cross
    if policy in ("general", "targeted", "random"):
        idx = (
            np.arange(SITES)
            if policy == "random"
            else budget.path(k, c if policy == "targeted" else None, SITES)
        )
        y = purchase(idx)
        return idx, region.predict(idx, y)
    if policy not in ("feedback", "fixed", "frozen", "shuffled"):
        raise ValueError("Unknown feedback rule")
    rng = np.random.default_rng([seed, 91441])
    idx = np.arange(sampling.START)
    y = purchase(idx)
    ordering = region.query if policy == "fixed" else region.predict(idx, y)
    while len(idx) < SITES:
        if policy == "feedback" and len(idx) > sampling.START:
            ordering = region.predict(idx, y)
        elif policy == "shuffled":
            ordering = region.predict(idx, y[rng.permutation(len(idx))])
        scores = boundary.variance(k, c, idx, ordering)
        j = int(np.argmax(scores))
        if j in idx or not np.isfinite(scores[j]):
            raise ValueError("Invalid site selection")
        next_site = np.array([j])
        y = np.vstack((y, purchase(next_site)))
        idx = np.append(idx, j)
    return idx, region.predict(idx, y)


def acquire(region, policy, pool, read, seed):
    """Enforce the budget and the five common starts separately for every policy."""
    seen = []

    def purchase(ids):
        if (
            ids.ndim != 1
            or not np.issubdtype(ids.dtype, np.integer)
            or not len(ids)
            or len(seen) + len(ids) > SITES
            or np.any(ids < 0)
            or np.any(ids >= len(pool))
            or len(set(seen + ids.tolist())) != len(seen) + len(ids)
            or (
                not seen
                and not np.array_equal(ids[: sampling.START], np.arange(sampling.START))
            )
        ):
            raise ValueError("Invalid or repeated purchase")
        seen.extend(ids.tolist())
        values = read(pool[ids])
        if (
            values.shape != (len(ids), len(external.markers))
            or not np.isfinite(values).all()
        ):
            raise ValueError("Expected one complete panel per site")
        return values

    idx, prediction = plan(region, policy, purchase, seed)
    if (
        len(seen) != SITES
        or not np.array_equal(seen, idx)
        or not np.isfinite(prediction).all()
    ):
        raise ValueError("Invalid plan or forecast")
    return set(seen[sampling.START :]), prediction


def trial(study, maps, reference, pool, test, read, seed, archived=False):
    if (
        study not in ("tonsil", "lymph_node")
        or reference.shape != (len(maps[0]), len(external.markers))
        or any(
            ids.ndim != 1
            or not np.issubdtype(ids.dtype, np.integer)
            or np.any(ids < 0)
            or np.any(ids >= len(reference))
            or len(np.unique(ids)) != len(ids)
            for ids in (pool, test)
        )
        or len(pool) != sampling.POOL
        or len(test) < 10
        or np.intersect1d(pool, test).size
    ):
        raise ValueError("Expected an external study and distinct eligible sites")
    _, k, c = sampling.design(maps, pool, test)["profiles"]
    region = Region(study, k, c, reference[pool], reference[test])
    forecasts = {"reference": region.query}
    paths = {}
    for policy in ARCHIVE if archived else POLICIES:
        paths[policy], forecasts[policy] = acquire(region, policy, pool, read, seed)
    # No policy receives a label from the hidden region. Score all at once.
    truth = read(test)
    for policy, pred in forecasts.items():
        values = sampling.rho(truth, pred)
        shared = np.nan
        if not archived and policy in paths:
            shared = len(paths[policy] & paths["feedback"])
        yield policy, values.mean(), shared, *values


def section(study, name, maps, reference, read, mask, archived):
    start, count = budget.FRESH if archived else NEW
    rows = []
    for j in range(count):
        seed = start + j
        pool, test = sampling.splits(maps[0], seed, region=mask == "region")
        for record in trial(study, maps, reference, pool, test, read, seed, archived):
            rows.append((study, name, mask, j, *record))
        if not archived and (j + 1) % 32 == 0:
            print(name, mask, f"{j + 1}/{count}", flush=True)
    return pd.DataFrame(rows, columns=[*COLUMNS, "rho", "shared", *external.markers])


def check(raw, archived):
    expected = set(ARCHIVE if archived else POLICIES) | {"reference"}
    n = budget.FRESH[1] if archived else NEW[1]
    groups = raw.groupby(["section", "mask", "repeat"])
    pairs = {
        (name, mask) for name in night_paired.SECTIONS for mask in night_bridge.MASKS
    }
    if (
        set(zip(raw.section, raw["mask"])) != pairs
        or not raw.study.eq(
            raw.section.map({key: s[0] for key, s in night_paired.SECTIONS.items()})
        ).all()
        or len(raw) != len(pairs) * n * len(expected)
        or raw.duplicated(COLUMNS).any()
        or set(raw.repeat) != set(range(n))
        or set(raw.policy) != expected
        or not groups.size().eq(len(expected)).all()
        or not np.isfinite(raw[external.markers]).all().all()
        or not np.allclose(
            raw[external.markers].mean(axis=1), raw.rho, atol=1e-12, rtol=0
        )
    ):
        raise ValueError("Incomplete section, mask, plan or marker data")
    if not archived:
        shared = raw.loc[raw.policy != "reference", "shared"]
        if (
            not shared.between(0, SITES - sampling.START).all()
            or not raw.loc[raw.policy == "feedback", "shared"]
            .eq(SITES - sampling.START)
            .all()
        ):
            raise ValueError("Invalid overlap")


def archived_scores(raw, previous):
    check(raw, True)
    keys = ["study", "section", "mask", "policy"]
    old = previous.loc[
        previous.phase.eq("fresh")
        & previous.study.isin(["tonsil", "lymph_node"])
        & previous.sites.isin([0, SITES])
    ].rename(columns={"donor": "section"})
    before = old.set_index(keys).rho.sort_index()
    after = raw.groupby(keys).rho.mean()
    if (
        len(after) != 24
        or not before.index.equals(after.index)
        or not np.allclose(before, after, atol=5.1e-9, rtol=0)
    ):
        raise ValueError("Earlier coverage or reference scores changed")
    return after.reset_index()


def summarize(raw):
    check(raw, False)
    values = ["rho", "shared"]
    sep = raw.groupby([*GROUP, "section", "policy"])[values].mean()
    summaries = sep.groupby([*GROUP, "policy"]).mean()
    markers = (
        raw.groupby([*GROUP, "section", "policy"])[external.markers]
        .mean()
        .groupby([*GROUP, "policy"])
        .mean()
    )
    scores = raw.set_index([*GROUP, "section", "repeat", "policy"]).rho.unstack(
        "policy"
    )
    rows = []
    for policy, against in [
        *(("feedback", p) for p in (*CONTROLS, "general", "random", "reference")),
        ("targeted", "general"),
        ("frozen", "fixed"),
        ("shuffled", "fixed"),
    ]:
        rows.append(
            (scores[policy] - scores[against])
            .rename("gain")
            .reset_index()
            .assign(policy=policy, against=against)
        )
    paired = pd.concat(rows, ignore_index=True)
    cols = [*GROUP, "policy", "against"]
    by_section = paired.groupby([*cols, "section"]).gain.mean()
    by_mask = paired.groupby([*cols, "repeat"]).gain.mean()
    contrasts = by_mask.groupby(cols).agg(
        gain="mean", masks="size", wins=lambda v: int((v > 0).sum())
    )
    contrasts["minimum"] = by_section.groupby(cols).min()
    contrasts = contrasts.reset_index()
    primary = contrasts.loc[
        contrasts["mask"].eq("region")
        & contrasts.policy.eq("feedback")
        & contrasts.against.isin(CONTROLS)
    ]
    decisions = primary.groupby("study").agg(
        smallest_gain=("gain", "min"),
        smallest_section_gain=("minimum", "min"),
        checks=("gain", "size"),
    )
    if len(decisions) != 2 or not decisions.checks.eq(4).all():
        raise ValueError("Expected four comparisons per study")
    decisions["passed"] = (decisions.smallest_gain >= 0.002) & (
        decisions.smallest_section_gain > 0
    )
    return {
        "summary": summaries.reset_index(),
        "sections": sep.reset_index(),
        "markers": markers.reset_index(),
        "masks": scores.reset_index(),
        "contrasts": contrasts,
        "section_contrasts": by_section.reset_index(),
        "decisions": decisions.reset_index(),
    }


def run(data, extra, archive):
    night_paired.sources(data, extra)
    train = night_paired.source_fit(data)
    old, new = [], []
    for name, (study, _, accession) in night_paired.SECTIONS.items():
        observations, xy, x = night_paired.load_rna(data, name, extra=extra)
        prior = ranks(night_paired.forecast(train, xy, x)["multiscale"])
        path = night_paired.path_for(data, f"{accession}_{name}_Protein.h5ad", extra)
        maps = sampling.features(xy, x)
        with h5py.File(path, "r") as h:
            read = night_bridge.panel_reader(h, observations, xy)
            for mask in night_bridge.MASKS:
                old.append(section(study, name, maps, prior, read, mask, True))
                new.append(section(study, name, maps, prior, read, mask, False))
    return {
        "archive": archived_scores(pd.concat(old, ignore_index=True), archive),
        **summarize(pd.concat(new, ignore_index=True)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--extra", type=Path)
    p.add_argument(
        "--archive", type=Path, default=Path("results/night/budget/donors.csv")
    )
    p.add_argument("--out", type=Path, default=Path("runs/night/port"))
    args = p.parse_args()
    results = run(args.data, args.extra, pd.read_csv(args.archive))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in results.items():
        table.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    print(results["decisions"].to_string(index=False))


if __name__ == "__main__":
    main()
