"""Compare targeted 15-site coverage with sites matched by distance and RNA."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import calibration, external, night_balance, night_bridge, night_paired, sampling
from . import night_budget as budget
from .transfer import panel, ranks

NEW = (271000003, 128)
SITES = 15
DRAWS = 4
KERNELS = ("position", "rna", "mixed")
PRIMARY = {"sprox": "mixed", "tonsil": "rna", "lymph_node": "rna"}
GROUPS = ("distance", "narrow", "rna", "joint")
PLAN_KEYS = ["kernel", "policy", "control"]
METRICS = [
    "rho",
    "mean_distance",
    "mean_profile",
    "overlap",
    "distance_gap",
    "profile_gap",
]


@dataclass(frozen=True)
class Image:
    study: str
    section: str
    donor: str
    xy: np.ndarray
    x: np.ndarray
    reference: np.ndarray
    read: Callable[[np.ndarray], np.ndarray]


def studies(data, extra):
    fields = night_balance.load(data)
    for donor in ("A+B", "D"):
        train = [f for f in fields if f.donor != donor]
        test = [f for f in fields if f.donor == donor]
        refs = calibration.prior_for_donor(train, [(f.xy, f.x) for f in test])
        for f, ref in zip(test, refs, strict=True):
            yield Image("sprox", f.name, donor, f.xy, f.x, ref, lambda i, y=f.y: y[i])
    night_paired.sources(data, extra)
    fit = night_paired.source_fit(data)
    for name, (study, _, acc) in night_paired.SECTIONS.items():
        obs, xy, x = night_paired.load_rna(data, name, extra=extra)
        ref = ranks(night_paired.forecast(fit, xy, x)["multiscale"])
        path = night_paired.path_for(data, f"{acc}_{name}_Protein.h5ad", extra)
        with h5py.File(path, "r") as h:
            yield Image(
                study, name, name, xy, x, ref, night_bridge.panel_reader(h, obs, xy)
            )


def bins(distance, profile):
    """Ordered candidate groups. The five common starts are never reassigned."""
    if (
        len(distance) != 320
        or profile.shape != distance.shape
        or not np.isfinite([distance, profile]).all()
    ):
        raise ValueError("Need 320 candidate distances and RNA scores")
    eligible = np.arange(sampling.START, len(distance))
    d = eligible[np.argsort(distance[eligible], kind="stable")]
    r = eligible[np.argsort(profile[eligible], kind="stable")]
    cells = [i[np.lexsort((i, profile[i]))] for i in d.reshape(7, 45)]
    return {
        "distance": d.reshape(35, 9),
        "narrow": d.reshape(105, 3),
        "rna": r.reshape(35, 9),
        "joint": np.stack(cells).reshape(35, 9),
    }


def replacements(distance, profile, seed):
    """Pair general and targeted plans by applying exactly the same permutations."""
    groups = bins(distance, profile)
    for index, name in enumerate(GROUPS):
        block = groups[name]
        for j in range(DRAWS):
            rng = np.random.default_rng([seed, index, j, 731])
            perm = np.arange(len(distance))
            perm[block] = rng.permuted(block, axis=1)
            yield name, perm


def kernels(maps, pool, test):
    design = sampling.design(maps, pool, test)
    _, x, y = design["xy"]
    _, r, s = design["profiles"]
    return {"position": (x, y), "rna": (r, s), "mixed": ((x + r) / 2, (y + s) / 2)}


def plan(designs, distance, seed):
    """All plans are frozen before revealing any protein measurements."""
    profile = (designs["rna"][1] ** 2).mean(axis=0)
    perm = list(replacements(distance, profile, seed))
    keys, paths, stats = [], [], []
    for kernel in KERNELS:
        k, c = designs[kernel]
        for name, target in [("general", None), ("targeted", c)]:
            order = budget.path(k, target, SITES)
            original = order[sampling.START :]
            for label, path in [
                ("chosen", order),
                *((tag, p[order]) for tag, p in perm),
            ]:
                extra = path[sampling.START :]
                shared = np.isin(extra, original).sum()
                stats.append(
                    (
                        distance[path].mean(),
                        profile[path].mean(),
                        shared,
                        np.abs(distance[extra] - distance[original]).mean(),
                        np.abs(profile[extra] - profile[original]).mean(),
                    )
                )
                paths.append(path)
                keys.append((kernel, name, label))
    return keys, np.stack(paths), np.array(stats)


def evaluate(study, model, paths, pool, test, reference, read):
    """Read the union once. Each replay receives only its own 15 chosen rows."""
    if (
        paths.ndim != 2
        or paths.shape[1] != SITES
        or not np.issubdtype(paths.dtype, np.integer)
        or np.any(np.diff(np.sort(paths, axis=1), axis=1) == 0)
        or np.any(paths[:, : sampling.START] != np.arange(sampling.START))
        or (paths < 0).any()
        or (paths >= len(pool)).any()
        or len(np.unique(pool)) != len(pool)
        or np.intersect1d(pool, test).size
    ):
        raise ValueError("Invalid paths or overlap between candidate and scoring sites")
    members, index = np.unique(paths.ravel(), return_inverse=True)
    measured = read(pool[members])[index.reshape(paths.shape)]
    prior, query = reference[pool], reference[test]
    forecasts = [
        budget.predict(study, *model, idx, y, prior, query)
        for idx, y in zip(paths, measured, strict=True)
    ]
    actual = ranks(read(test))
    # Cache the target ranks across plans and use the sampling.rho convention.
    truth = (actual * actual).sum(axis=0)
    values = []
    for forecast in forecasts:
        z = ranks(forecast)
        denom = np.sqrt(truth * (z * z).sum(axis=0))
        values.append(
            np.divide(
                (actual * z).sum(axis=0),
                denom,
                out=np.zeros_like(denom),
                where=denom > 0,
            )
        )
    return np.stack(values)


def trial(image, maps, spacing, seed):
    pool, test = sampling.splits(image.xy, seed, region=True)
    designs = kernels(maps, pool, test)
    distance = cKDTree(image.xy[test]).query(image.xy[pool], workers=1)[0] / spacing
    keys, paths, stats = plan(designs, distance, seed)
    predictor = designs[PRIMARY[image.study]]
    rho = evaluate(
        image.study, predictor, paths, pool, test, image.reference, image.read
    )
    if not np.isfinite(rho).all():
        raise ValueError("Nonfinite correlation")
    return keys, np.column_stack([rho.mean(axis=1), stats, rho])


def section(image, archived):
    maps = sampling.features(image.xy, image.x)
    spacing = np.median(cKDTree(maps[0]).query(maps[0], k=2, workers=1)[0][:, 1])
    if spacing <= 0:
        raise ValueError("Invalid spot spacing")
    metadata = (image.study, image.section, image.donor)
    if archived:
        start, count = budget.FRESH
        rows = []
        for j in range(count):
            pool, test = sampling.splits(image.xy, start + j, region=True)
            result = budget.replay(
                image.study,
                maps,
                image.reference,
                pool,
                test,
                image.read,
                spacing,
                (SITES,),
            )
            rows.extend(
                (*metadata, j, key, rho, dist)
                for key, n, rho, dist in result
                if n == SITES
            )
        return pd.DataFrame(
            rows,
            columns=[
                "study",
                "section",
                "donor",
                "repeat",
                "policy",
                "rho",
                "mean_distance",
            ],
        )
    start, count = NEW
    records = []
    for j in range(count):
        keys, values = trial(image, maps, spacing, start + j)
        records.extend(
            (*metadata, j, *key, *row) for key, row in zip(keys, values, strict=True)
        )
        if (j + 1) % 16 == 0:
            print(f"{image.section}: {j + 1}/{count} masks", flush=True)
    markers = panel if image.study == "sprox" else external.markers
    cols = ["study", "section", "donor", "repeat", *PLAN_KEYS, *METRICS, *markers]
    raw = pd.DataFrame(records, columns=cols)
    # First average the four matched draws within a mask.
    return raw.groupby(cols[:7], sort=False, as_index=False).mean()


def archived_scores(archived, reference):
    """Average sections within donor and check the two previous 15-site arms."""
    cols = ["study", "donor", "policy"]
    values = ["rho", "mean_distance"]
    counts = archived.groupby(["study", "section", "policy"]).repeat.nunique()
    if (
        (counts != budget.FRESH[1]).any()
        or len(counts) != 14
        or len(archived) != 14 * budget.FRESH[1]
    ):
        raise ValueError("Missing archived masks")
    before = reference.loc[
        reference.phase.eq("fresh")
        & reference["mask"].eq("region")
        & reference.sites.eq(SITES),
        cols + values,
    ].set_index(cols)
    after = archived.groupby(cols + ["repeat"])[values].mean().groupby(cols).mean()
    if len(before) != 12 or not before.index.sort_values().equals(after.index):
        raise ValueError("Incomplete archived budget scores")
    before = before.loc[after.index]
    if not np.allclose(before, after, atol=5.1e-9, rtol=0):
        raise ValueError("Prior regional coverage changed")
    return after.reset_index()


def paired(frame):
    """A matched gain can come from replacing the general plan as well."""
    keys = ["study", "kernel", "donor", "repeat"]
    wide = frame.set_index(keys + ["policy", "control"]).rho.unstack(
        ["policy", "control"]
    )
    if not np.isfinite(wide).all().all():
        raise ValueError("Missing plan observations")
    t = wide["targeted", "chosen"]
    g = wide["general", "chosen"]
    groups = []
    for match in GROUPS:
        dt = wide["targeted", match]
        dg = wide["general", match]
        groups.append(
            pd.DataFrame(
                {
                    "match": match,
                    "targeted": t,
                    "general": g,
                    "matched_targeted": dt,
                    "matched_general": dg,
                    "gain": t - g,
                    "matched_gain": dt - dg,
                    "target_premium": t - dt,
                    "general_premium": g - dg,
                    "excess": (t - g) - (dt - dg),
                }
            ).reset_index()
        )
    return pd.concat(groups, ignore_index=True)


def decisions(contrasts):
    keys = ["study", "kernel", "match"]
    columns = [
        "targeted",
        "general",
        "matched_targeted",
        "matched_general",
        "gain",
        "matched_gain",
        "target_premium",
        "general_premium",
        "excess",
    ]
    checked = ["gain", "target_premium", "excess"]
    by_donor = contrasts.groupby(keys + ["donor"])[columns].mean()
    group = contrasts.groupby(keys + ["repeat"])[columns]
    if not group.size().eq(2).all():
        raise ValueError("Expected two donors or external sections for each mask")
    masks = group.mean()
    stats = masks.groupby(keys).mean()
    stats["masks"] = masks.groupby(keys).size()
    for k in [*checked, "matched_gain"]:
        stats[k + "_min"] = by_donor[k].groupby(keys).min()
        stats[k + "_wins"] = (masks[k] > 0).groupby(keys).sum()
    stats = stats.reset_index()

    def primary(table):
        return table[
            table["match"].eq("distance") & table.study.map(PRIMARY).eq(table.kernel)
        ].copy()

    main = primary(stats)
    for k in checked:
        main[k + "_pass"] = (main[k] >= 0.002) & (main[k + "_min"] > 0)
    main["passed"] = main[[k + "_pass" for k in checked]].all(axis=1)
    return {
        "contrasts": stats,
        "donor_contrasts": by_donor.reset_index(),
        "masks": primary(masks.reset_index()),
        "decisions": main,
    }


def summarize(raw):
    keys = ["study", *PLAN_KEYS]
    expected = {
        (name, policy, tag)
        for name in KERNELS
        for policy in ("targeted", "general")
        for tag in ("chosen", *GROUPS)
    }
    if not np.isfinite(raw[METRICS]).all().all():
        raise ValueError("Invalid scores or selected-site statistics")
    rows = []
    for (study, name), frame in raw.groupby(["study", "section"]):
        if (
            study not in PRIMARY
            or frame.donor.nunique() != 1
            or frame.duplicated(["repeat", *PLAN_KEYS]).any()
            or set(frame.repeat) != set(range(NEW[1]))
            or len(frame) != len(expected) * NEW[1]
            or set(frame[PLAN_KEYS].itertuples(index=False, name=None)) != expected
        ):
            raise ValueError(f"Invalid plans or masks in {name}")
        markers = panel if study == "sprox" else external.markers
        if not np.allclose(
            frame[markers].mean(axis=1, skipna=False), frame.rho, atol=1e-12, rtol=0
        ):
            raise ValueError("Changed marker roster")
        rows.append(
            frame.groupby(keys + ["donor", "section"])[markers]
            .mean()
            .reset_index()
            .melt(
                id_vars=[*keys, "donor", "section"], var_name="marker", value_name="rho"
            )
        )
    by_marker = (
        pd.concat(rows, ignore_index=True)
        .groupby(keys + ["donor", "marker"])
        .rho.mean()
    )
    if len(rows) != 7 or set(raw.study) != set(PRIMARY):
        raise ValueError("Expected seven sections in three studies")
    by_section = raw.groupby(keys + ["donor", "section"])[METRICS].mean()
    per_mask = raw.groupby(keys + ["donor", "repeat"])[METRICS].mean()
    donors = per_mask.groupby(keys + ["donor"]).mean()
    return {
        "summary": donors.groupby(keys).mean().reset_index(),
        "donors": donors.reset_index(),
        "sections": by_section.reset_index(),
        "markers": by_marker.groupby(keys + ["marker"]).mean().reset_index(),
        **decisions(paired(per_mask.reset_index())),
    }


def run(data, extra, reference):
    archive, new = [], []
    for image in studies(data, extra):
        archive.append(section(image, True))
        new.append(section(image, False))
    return {
        "archive": archived_scores(pd.concat(archive, ignore_index=True), reference),
        **summarize(pd.concat(new, ignore_index=True)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--extra", type=Path)
    p.add_argument(
        "--archive", type=Path, default=Path("results/night/budget/donors.csv")
    )
    p.add_argument("--out", type=Path, default=Path("runs/night/distance"))
    args = p.parse_args()
    results = run(args.data, args.extra, pd.read_csv(args.archive))
    args.out.mkdir(exist_ok=True, parents=True)
    for name, table in results.items():
        table.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    print(results["decisions"].to_string(index=False))


if __name__ == "__main__":
    main()
