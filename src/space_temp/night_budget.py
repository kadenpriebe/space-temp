"""Compare the measurement budgets for a known target area and for general coverage."""

import argparse
import tarfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import (
    calibration,
    download,
    night_blend,
    night_bridge,
    night_paired,
    sampling,
    sweep_links,
)
from .links import rna
from .transfer import ranks

BUDGETS = (5, 10, 15, 20, 30, 45, 60)
FRESH = (170000003, 128)
ORIGINAL = "sprox"
TISSUES = (ORIGINAL, "tonsil", "lymph_node")


def path(kernel, cross=None, total=60):
    """Update the target covariance Gram matrix after each chosen location."""
    if not sampling.START <= total <= len(kernel) or kernel.shape != (
        len(kernel),
        len(kernel),
    ):
        raise ValueError("Bad pool size or budget")
    post = kernel.copy()
    gram = None if cross is None else cross.T @ cross
    order = []
    for n in range(total):
        if n < sampling.START:
            j = n
        else:
            reduction = (
                np.einsum("ij,ij->j", post, post) if gram is None else gram.diagonal()
            )
            score = reduction / (post.diagonal() + sampling.NOISE)
            score[order] = -np.inf
            j = int(score.argmax())
        order.append(j)
        v = post[:, j].copy()
        d = v[j] + sampling.NOISE
        if gram is not None:
            a = gram[:, j].copy()
            step = np.outer(a, v) / d
            gram -= step + step.T
            gram += a[j] * np.outer(v, v) / (d * d)
        post -= np.outer(v, v) / d
    return np.asarray(order)


def predict(kind, k, c, idx, y, prior, query):
    if kind == ORIGINAL:
        error = ranks(y) - ranks(prior[idx])
        fit = np.linalg.solve(
            k[np.ix_(idx, idx)] + sampling.NOISE * np.eye(len(idx)), error
        )
        return query + 0.5 * c[:, idx] @ fit
    measured = dict(night_bridge.update(k, c, idx, y, prior, query))["measured"]
    # Preserve the earlier interpolation order. Reassociating the sum can
    # change which standardized ranks tie at machine precision.
    b = night_blend.standard(measured)
    return b + 0.5 * (night_blend.standard(query) - b)


def replay(kind, maps, reference, pool, test, read, spacing, budgets=BUDGETS):
    if np.intersect1d(pool, test).size or len(np.unique(pool)) != len(pool):
        raise ValueError("Repeated candidate or target overlap")
    if (
        kind not in TISSUES
        or tuple(sorted(set(budgets))) != budgets
        or budgets[0] < sampling.START
    ):
        raise ValueError("Invalid study or site counts")
    design = sampling.design(maps, pool, test)
    _, k, c = design["profiles"]
    if kind == ORIGINAL:
        k = (k + design["xy"][1]) / 2
        c = (c + design["xy"][2]) / 2
    paths = {"general": path(k, total=budgets[-1]), "targeted": path(k, c, budgets[-1])}
    xy = maps[0]
    d = cKDTree(xy[test]).query(xy[pool])[0] / spacing
    prior, query = reference[pool], reference[test]
    predictions = [("reference", 0, query, np.nan)]
    for method, order in paths.items():
        seen = []
        for n in budgets:
            idx = order[:n]
            seen.extend(read(pool[idx[len(seen) :]]))
            yhat = predict(kind, k, c, idx, np.stack(seen), prior, query)
            predictions.append((method, n, yhat, d[idx].mean()))
    actual = read(test)
    return [
        (m, n, sampling.rho(actual, v).mean(), dist) for m, n, v, dist in predictions
    ]


def section(kind, name, donor, xy, x, reference, read):
    maps = sampling.features(xy, x)
    spacing = np.median(cKDTree(maps[0]).query(maps[0], k=2)[0][:, 1])
    if spacing <= 0:
        raise ValueError("Invalid spatial scale")
    seed_n = (
        (13001, 32) if kind == ORIGINAL else (night_bridge.SEED, night_bridge.REPEATS)
    )
    rows = []
    for phase, (seed, n) in [("original", seed_n), ("fresh", FRESH)]:
        for mask in night_bridge.MASKS:
            for i in range(n):
                pool, test = sampling.splits(xy, seed + i, region=mask == "region")
                output = replay(kind, maps, reference, pool, test, read, spacing)
                rows.extend(
                    (kind, name, donor, phase, mask, i, *values) for values in output
                )
            print(name, phase, mask, n, flush=True)
    return rows


def studies(data, extra):
    path = data / "stonsil.tar"
    download.verify_file(path, download.manifest()[path.name])
    with tarfile.open(path) as z:
        fields = [
            sweep_links.Field(name, "D" if name == "D1" else "A+B", *rna(z, name))
            for name in ("A1", "B1", "D1")
        ]
    for donor in ("A+B", "D"):
        train = [f for f in fields if f.donor != donor]
        test = [f for f in fields if f.donor == donor]
        refs = calibration.prior_for_donor(train, [(f.xy, f.x) for f in test])
        for f, ref in zip(test, refs, strict=True):
            yield section(
                ORIGINAL,
                f.name,
                donor,
                f.xy,
                f.x,
                ref,
                lambda ids, field=f: field.y[ids],
            )

    night_paired.sources(data, extra)
    fit = night_paired.source_fit(data)
    for name, (tissue, _, acc) in night_paired.SECTIONS.items():
        obs, xy, x = night_paired.load_rna(data, name, extra=extra)
        ref = ranks(night_paired.forecast(fit, xy, x)["multiscale"])
        filename = night_paired.path_for(data, f"{acc}_{name}_Protein.h5ad", extra)
        with h5py.File(filename, "r") as h:
            read = night_bridge.panel_reader(h, obs, xy)
            yield section(tissue, name, name, xy, x, ref, read)


def summarize(records):
    keys = ["study", "phase", "mask"]
    arms = ["policy", "sites"]
    columns = keys + ["repeat", "donor", *arms]
    by = records.groupby(columns)[["rho", "mean_distance"]].mean()
    donors = by.groupby(keys + ["donor", *arms]).mean().reset_index()
    averages = (
        donors.groupby(keys + arms)[["rho", "mean_distance"]].mean().reset_index()
    )
    contrasts = []
    for name, subset in by.rho.unstack(arms).groupby(keys):
        diff = subset["targeted", 15] - subset["general", 30]
        gain = (subset["targeted", 15] - subset["general", 15]).mean()
        value = (subset["general", 30] - subset["reference", 0]).mean()
        by_mask = diff.groupby("repeat").mean()
        by_donor = diff.groupby("donor").mean()
        if len(by_donor) != 2 or not np.isfinite(subset.to_numpy()).all():
            raise ValueError("Incomplete contrasts")
        passed = (
            diff.mean() >= -0.002
            and by_donor.min() >= -0.005
            and gain >= 0.002
            and value >= 0.010
        )
        contrasts.append(
            [
                *name,
                len(by_mask),
                diff.mean(),
                by_donor.min(),
                gain,
                value,
                int((by_mask > 0).sum()),
                by_mask.quantile(0.1),
                by_mask.quantile(0.9),
                bool(passed),
            ]
        )
    contrast = pd.DataFrame(
        contrasts,
        columns=[
            *keys,
            "masks",
            "gain_15_vs_30",
            "minimum_donor",
            "gain_15_vs_15",
            "gain_30_vs_0",
            "wins",
            "p10",
            "p90",
            "passed",
        ],
    )
    return {"summary": averages, "donors": donors, "comparisons": contrast}


def check(averages, root):
    selected = (
        averages[averages.phase.eq("original")]
        .set_index(["study", "mask", "policy", "sites"])
        .rho
    )
    old = pd.read_csv(root / "boundary/summary.csv")
    prev = (
        old[old.phase.eq("original") & old.model.eq("mixed") & old.sites.eq(15)]
        .set_index(["mask", "policy"])
        .rho
    )
    other = pd.read_csv(root / "blend/summary.csv")
    blend = (
        other[other.phase.eq("original") & other.model.eq("half")]
        .set_index(["tissue", "mask", "sites"])
        .rho
    )
    for mask in night_bridge.MASKS:
        for tag, name in [("general", "mixed"), ("targeted", "target")]:
            if abs(selected[ORIGINAL, mask, tag, 15] - prev[mask, name]) > 5.1e-9:
                raise ValueError("Original assay replay mismatch")
        for kind in TISSUES[1:]:
            for n in [15, 30, 60]:
                if (
                    abs(selected[kind, mask, "general", n] - blend[kind, mask, n])
                    > 5.1e-9
                ):
                    raise ValueError(
                        f"External assay replay mismatch at {kind} {mask} {n}, {selected[kind, mask, 'general', n]} vs {blend[kind, mask, n]}"
                    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--extra", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/night/budget"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    blocks = []
    for rows in studies(args.data, args.extra):
        block = pd.DataFrame(
            rows,
            columns=[
                "study",
                "section",
                "donor",
                "phase",
                "mask",
                "repeat",
                "policy",
                "sites",
                "rho",
                "mean_distance",
            ],
        )
        blocks.append(block)
    tables = summarize(pd.concat(blocks, ignore_index=True))
    check(tables["summary"], Path("results/night"))
    for name, frame in tables.items():
        frame.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    print(tables["comparisons"].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
