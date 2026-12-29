"""Reconstruct a hidden protein region from coordinates and 15 outside readings."""

import argparse
import tarfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from . import download, external, night_bridge, night_paired, sampling
from . import night_budget as budget
from . import night_distance as distance
from .transfer import panel, prox, ranks

NEW = (381000007, 128)
KEYS = ["selection", "policy", "predictor"]
PRIMARY = {"placement": 0.002, "rna_at_same_sites": 0.010}


def position_kernel(xy, pool, test):
    """Return the original coordinate kernel and raw squared target distances."""
    xy = xy.astype(float)
    d = cdist(xy[pool], xy[pool], "sqeuclidean")
    c = cdist(xy[test], xy[pool], "sqeuclidean")
    scale = max(np.median(d), 1e-12) * 0.22
    if np.any(c <= 0) or not np.isfinite(c).all():
        raise ValueError("Expected distinct positions inside and outside the region")
    return (np.exp(-d / scale), np.exp(-c / scale)), c


def choose(kernel, cross):
    return {
        "general": budget.path(kernel, total=distance.SITES),
        "targeted": budget.path(kernel, cross, total=distance.SITES),
    }


def local(kernel, cross, idx, observed):
    """A zero-mean model conditioned on ranks at just the purchased sites."""
    if len(idx) != distance.SITES or len(idx) != len(observed):
        raise ValueError("Expected 15 purchased sites")
    gram = kernel[np.ix_(idx, idx)] + sampling.NOISE * np.eye(len(idx))
    projection = np.linalg.solve(gram, cross[:, idx].T).T
    return projection @ ranks(observed)


def inverse(squared, idx, observed):
    weights = 1.0 / squared[:, idx]
    return (weights / weights.sum(axis=1, keepdims=True)) @ ranks(observed)


def trial(xy, pool, test, read, *, study=None, design=None, reference=None):
    """Omit all three optional arguments for a complete RNA-free replay."""
    if (
        len(np.unique(pool)) != sampling.POOL
        or len(pool) != sampling.POOL
        or np.intersect1d(pool, test).size
    ):
        raise ValueError("Invalid candidate pool or target overlap")
    if not ((study is None) == (reference is None) == (design is None)):
        raise ValueError("Incomplete RNA comparison")
    position, squared = position_kernel(xy, pool, test)
    plans = {"position": choose(*position)}
    predictions = {}
    if design is not None:
        plans["study"] = choose(*design)
        predictions["none", "none", "reference"] = reference[test]

    # Freeze all plans before reading. Each predictor sees exactly its own 15 rows.
    for selection, policies in plans.items():
        for policy, idx in policies.items():
            if len(np.unique(idx)) != distance.SITES or not np.array_equal(
                idx[: sampling.START], np.arange(sampling.START)
            ):
                raise ValueError("Invalid selected sites or shared starts")
            y = read(pool[idx])
            predictions[selection, policy, "position"] = local(*position, idx, y)
            predictions[selection, policy, "inverse"] = inverse(squared, idx, y)
            if design is not None:
                predictions[selection, policy, "measured"] = local(*design, idx, y)
                predictions[selection, policy, "full"] = budget.predict(
                    study, *design, idx, y, reference[pool], reference[test]
                )
    truth = read(test)
    return {key: sampling.rho(truth, value) for key, value in predictions.items()}


def section(image, archived=False):
    start, count = distance.NEW if archived else NEW
    maps = sampling.features(image.xy, image.x)
    rows = []
    for j in range(count):
        pool, test = sampling.splits(image.xy, start + j, region=True)
        design = distance.kernels(maps, pool, test)[distance.PRIMARY[image.study]]
        scores = trial(
            image.xy,
            pool,
            test,
            image.read,
            study=image.study,
            design=design,
            reference=image.reference,
        )
        for key, values in scores.items():
            if not archived or key[-1] == "full":
                rows.append(
                    (
                        image.study,
                        image.section,
                        image.donor,
                        j,
                        *key,
                        values.mean(),
                        *values,
                    )
                )
    markers = panel if image.study == "sprox" else external.markers
    return pd.DataFrame(
        rows, columns=["study", "section", "donor", "repeat", *KEYS, "rho", *markers]
    )


def archived_scores(raw, previous):
    """Match all 28 fixed-selector, fixed-predictor cross-checks by section."""
    keys = ["study", "section", "donor", "policy", "selection"]
    old = previous.loc[
        previous.control.eq("chosen")
        & (
            previous.kernel.eq("position")
            | previous.study.map(distance.PRIMARY).eq(previous.kernel)
        )
    ].copy()
    old["selection"] = np.where(old.kernel.eq("position"), "position", "study")
    before = old.set_index(keys).rho.sort_index()
    after = raw.groupby(keys).rho.mean()
    if (
        len(after) != 28
        or not before.index.equals(after.index)
        or len(raw) != 28 * distance.NEW[1]
        or not raw.groupby(keys).repeat.nunique().eq(distance.NEW[1]).all()
    ):
        raise ValueError("Missing archived masks or sections")
    if not np.allclose(before, after, rtol=0, atol=5.1e-9):
        raise ValueError("Earlier scores changed")
    return after.reset_index()


def paired(frame):
    """The fixed-site and changed-site gains sum to the total difference."""
    keys = ["study", "donor", "repeat"]
    table = frame.set_index(keys + KEYS).rho.unstack(KEYS)
    expected = {
        (s, p, f)
        for s in ("position", "study")
        for p in ("targeted", "general")
        for f in ("position", "inverse", "measured", "full")
    } | {("none", "none", "reference")}
    if set(table.columns) != expected or not np.isfinite(table).all().all():
        raise ValueError("Incomplete selection and prediction cross")
    pt = table["position", "targeted", "position"]
    pg = table["position", "general", "position"]
    it = table["position", "targeted", "inverse"]
    ig = table["position", "general", "inverse"]
    mt = table["position", "targeted", "measured"]
    ft = table["position", "targeted", "full"]
    st = table["study", "targeted", "full"]
    sg = table["study", "general", "full"]
    ref = table["none", "none", "reference"]
    return pd.DataFrame(
        {
            "placement": pt - pg,
            "rna_at_same_sites": ft - pt,
            "inverse_placement": it - ig,
            "full_over_inverse": ft - it,
            "kernel_change": mt - pt,
            "full_over_measured": ft - mt,
            "selection_change": st - ft,
            "total_change": st - pt,
            "full_placement": st - sg,
            "update_positions": ft - ref,
            "update_study": st - ref,
        }
    ).reset_index()


def comparisons(frame):
    contrasts = paired(frame)
    values = list(contrasts.columns[3:])
    by_donor = contrasts.groupby(["study", "donor"])[values].mean()
    by_mask = contrasts.groupby(["study", "repeat"])[values]
    if not by_mask.size().eq(2).all() or len(by_donor) != 6:
        raise ValueError("Need both donors or sections for every mask")
    masks = by_mask.mean()
    rows = []
    for study in distance.PRIMARY:
        scores = masks.loc[study]
        donors = by_donor.loc[study]
        for name in values:
            v = scores[name]
            rows.append(
                (study, name, v.mean(), donors[name].min(), int((v > 0).sum()), len(v))
            )
    summary = pd.DataFrame(
        rows, columns=["study", "contrast", "gain", "minimum", "positive", "masks"]
    )
    decisions = summary.loc[summary.contrast.isin(PRIMARY)].copy()
    decisions["margin"] = decisions.contrast.map(PRIMARY)
    decisions["passed"] = (decisions.gain >= decisions.margin) & (decisions.minimum > 0)
    return {
        "masks": masks.reset_index(),
        "donor_contrasts": by_donor.reset_index(),
        "contrasts": summary,
        "decisions": decisions,
    }


def summarize(raw):
    key = ["study", *KEYS]
    markers_by_study = []
    for (study, name), part in raw.groupby(["study", "section"]):
        markers = panel if study == "sprox" else external.markers
        if (
            len(part) != 17 * NEW[1]
            or set(part.repeat) != set(range(NEW[1]))
            or part.donor.nunique() != 1
            or part.duplicated(["repeat", *KEYS]).any()
            or not np.isfinite(part[markers]).all().all()
            or not np.allclose(part[markers].mean(axis=1), part.rho, rtol=0, atol=1e-12)
        ):
            raise ValueError(f"Invalid masks or markers in {name}")
        means = part.groupby([*key, "donor", "section"])[markers].mean().reset_index()
        markers_by_study.append(
            means.melt(
                id_vars=[*key, "donor", "section"], var_name="marker", value_name="rho"
            )
        )
    if len(markers_by_study) != 7 or set(raw.study) != set(distance.PRIMARY):
        raise ValueError("Need seven sections and three studies")
    marker = (
        pd.concat(markers_by_study, ignore_index=True)
        .groupby([*key, "donor", "marker"])
        .rho.mean()
    )
    per_mask = raw.groupby([*key, "donor", "repeat"]).rho.mean()
    donors = per_mask.groupby([*key, "donor"]).mean()
    return {
        "summary": donors.groupby(key).mean().reset_index(),
        "sections": raw.groupby([*key, "donor", "section"]).rho.mean().reset_index(),
        "donors": donors.reset_index(),
        "markers": marker.groupby([*key, "marker"]).mean().reset_index(),
        **comparisons(per_mask.reset_index()),
    }


def run(data, extra, prior):
    archived = []
    new = []
    for image in distance.studies(data, extra):
        archived.append(section(image, True))
        new.append(section(image))
        print("Scored", image.section, flush=True)
    return {
        "archive": archived_scores(pd.concat(archived, ignore_index=True), prior),
        **summarize(pd.concat(new, ignore_index=True)),
    }


def protein_sections(data, extra):
    """Read position and protein data without loading an RNA expression matrix."""
    archive = data / "stonsil.tar"
    download.verify_file(archive, night_paired.files()[archive.name])
    with tarfile.open(archive) as z:
        for name in ("A1", "B1", "D1"):
            xy, counts, incidence = prox(z, name)
            values = (incidence @ counts).T / np.maximum(1, counts.sum(axis=0))[:, None]
            yield name, xy, lambda idx, y=values: y[idx]

    for name, (_, _, accession) in night_paired.SECTIONS.items():
        filename = f"{accession}_{name}_Protein.h5ad"
        path = night_paired.path_for(data, filename, extra)
        download.verify_file(path, night_paired.files()[filename])
        with h5py.File(path, "r") as h:
            obs = pd.Index(h["obs/_index"].asstr()[:])
            xy = h["obsm/spatial"][:].astype(float)
            yield name, xy, night_bridge.panel_reader(h, obs, xy)


def verify_positions(data, extra, sections):
    """Repeat all four coordinate-only arms from proteins and metadata alone."""
    rows = []
    for name, xy, read in protein_sections(data, extra):
        for j in range(NEW[1]):
            pool, test = sampling.splits(xy, NEW[0] + j, region=True)
            for key, score in trial(xy, pool, test, read).items():
                rows.append((name, *key, score.mean()))
    keys = ["section", *KEYS]
    after = pd.DataFrame(rows, columns=[*keys, "rho"]).groupby(keys).rho.mean()
    before = (
        sections.loc[
            sections.selection.eq("position")
            & sections.predictor.isin(["position", "inverse"])
        ]
        .set_index(keys)
        .rho.sort_index()
    )
    if len(after) != 28 or not before.index.equals(after.index):
        raise ValueError("Missing coordinate-only arm or section")
    if not np.allclose(before, after, rtol=0, atol=5.1e-9):
        raise ValueError("Coordinate-only results changed")
    return len(after)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--extra", type=Path)
    p.add_argument(
        "--archive", type=Path, default=Path("results/night/distance/sections.csv")
    )
    p.add_argument("--out", type=Path, default=Path("runs/night/position"))
    p.add_argument(
        "--check-positions",
        type=Path,
        metavar="SECTIONS_CSV",
        help="Replay positions only and check against this section table",
    )
    args = p.parse_args()
    if args.check_positions:
        n = verify_positions(args.data, args.extra, pd.read_csv(args.check_positions))
        print("Verified coordinate-only section scores", n)
        return
    results = run(args.data, args.extra, pd.read_csv(args.archive))
    args.out.mkdir(exist_ok=True, parents=True)
    for name, table in results.items():
        table.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    print(results["decisions"].to_string(index=False))


if __name__ == "__main__":
    main()
