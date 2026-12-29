"""Replay a protein sampling budget under a cross-assay RNA reference."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from . import external, night_paired, sampling
from .transfer import ranks

BUDGETS = (5, 15, 30, 60, 120)
SEED = 20261229
REPEATS = 128
MASKS = ("scattered", "region")
POLICIES = ("random", "representative", "coverage")
SHUFFLES = 16
BASE = ("none", 0, "reference")
PRIMARY = ("coverage", 15, "full")
CONTROLS = {
    "zero_sites": BASE,
    "sites_alone": ("coverage", 15, "measured"),
    "random": ("random", 15, "full"),
    "representative": ("representative", 15, "full"),
    "quarter": ("coverage", 15, "quarter"),
    "shuffled": ("coverage", 15, "shuffled"),
}


def panel_reader(h, obs, xy):
    """Check metadata once, then read only explicitly authorized rows and markers."""
    protein_obs = pd.Index(h["obs/_index"].asstr()[:])
    labels = pd.Index(h["var/_index"].asstr()[:])
    if not (obs.is_unique and protein_obs.is_unique and labels.is_unique):
        raise ValueError("Duplicate identifiers in paired data")
    order = protein_obs.get_indexer(obs)
    if len(obs) != len(protein_obs) or (order < 0).any():
        raise ValueError("Inconsistent barcode sets")
    if not np.array_equal(h["obsm/spatial"][:][order], xy):
        raise ValueError("Coordinates disagree after barcode alignment")
    cols = labels.get_indexer(external.names)
    if (cols < 0).any() or h["X"].shape != (len(obs), len(labels)):
        raise ValueError("Invalid protein matrix or missing markers")

    def read(indices):
        idx = np.asarray(indices)
        if (
            idx.ndim != 1
            or not np.issubdtype(idx.dtype, np.integer)
            or len(np.unique(idx)) != len(idx)
            or np.any(idx < 0)
            or np.any(idx >= len(obs))
        ):
            raise ValueError("Expected distinct valid site indices")
        rows = order[idx]
        seq = rows.argsort()
        mat = h["X"]
        result = np.column_stack([mat[rows[seq], j] for j in cols])[np.argsort(seq)]
        if not np.isfinite(result).all():
            raise ValueError("Missing panel measurement")
        return result

    return read


def plans(kernel, budgets=BUDGETS):
    """Compute three nested plans from RNA similarity alone."""
    if not budgets or tuple(sorted(set(budgets))) != tuple(budgets):
        raise ValueError("Need increasing distinct budgets")
    total = max(budgets)
    if min(budgets) < sampling.START or total > len(kernel):
        raise ValueError("Budget does not fit available sites")
    start = np.arange(sampling.START)
    representative = list(start)
    nearest = kernel[:, start].max(axis=1)
    coverage = []
    posterior = kernel.copy()
    for step in range(total):
        if step < sampling.START:
            selected = step
        else:
            gain = np.maximum(kernel - nearest[:, None], 0).sum(axis=0)
            gain[representative] = -np.inf
            i = int(np.argmax(gain))
            representative.append(i)
            nearest = np.maximum(nearest, kernel[:, i])
            variance = np.maximum(posterior.diagonal(), 0)
            score = np.einsum("ij,ij->j", posterior, posterior) / (
                variance + sampling.NOISE
            )
            score[coverage] = -np.inf
            selected = int(np.argmax(score))
        coverage.append(selected)
        col = posterior[:, selected].copy()
        posterior -= np.outer(col, col) / (max(col[selected], 0) + sampling.NOISE)
    return {
        "random": np.arange(total),
        "representative": np.array(representative),
        "coverage": np.array(coverage),
    }


def update(kernel, cross, idx, observed, reference, query, permutations=()):
    """Normalize updates only within the measured subset, never over a test image."""
    gram = kernel[np.ix_(idx, idx)] + sampling.NOISE * np.eye(len(idx))
    projection = np.linalg.solve(gram, cross[:, idx].T).T
    actual = ranks(observed)
    expected = ranks(reference[idx])
    correction = projection @ (actual - expected)
    yield "measured", projection @ actual
    yield "quarter", query + 0.25 * correction
    yield "full", query + correction
    for perm in permutations:
        yield "shuffled", query + projection @ (actual[perm] - expected)


def forecasts(design, reference, pool, test, read, seed, budgets=BUDGETS):
    """Visit the permitted prefix of each plan, producing all predictions before scoring."""
    if len(np.intersect1d(pool, test)) or len(np.unique(pool)) != len(pool):
        raise ValueError("Scoring locations must be disjoint from distinct candidates")
    _, kernel, cross = design
    prior = reference[pool]
    query = reference[test]
    results = {BASE: [query]}
    strategies = plans(kernel, budgets)
    for policy, path in strategies.items():
        values = []
        for n in budgets:
            idx = path[:n]
            values.extend(read(pool[path[len(values) : n]]))
            permutations = ()
            if policy == "coverage" and n == 15:
                rng = np.random.default_rng([seed, 15485863])
                permutations = [rng.permutation(n) for _ in range(SHUFFLES)]
            for model, pred in update(
                kernel, cross, idx, np.stack(values), prior, query, permutations
            ):
                results.setdefault((policy, n, model), []).append(pred)
    return results


def score(predictions, targets):
    """For the shuffle check, average scores across permutations, not predictions."""
    return {
        key: np.mean([sampling.rho(targets, p) for p in group], axis=0)
        for key, group in predictions.items()
    }


def section_replay(xy, x, reference, read, mask, repeats):
    maps = sampling.features(xy, x)
    rows = []
    for repeat in range(repeats):
        seed = SEED + repeat
        pool, test = sampling.splits(xy, seed, region=mask == "region")
        matrices = sampling.design(maps, pool, test)["profiles"]
        estimates = forecasts(matrices, reference, pool, test, read, seed)
        data = score(estimates, read(test))
        rows.extend((repeat, *arm, *values) for arm, values in data.items())
    return pd.DataFrame(
        rows, columns=["repeat", "policy", "sites", "model", *external.markers]
    )


def replay(data, extra=None, repeats=REPEATS):
    night_paired.sources(data, extra)
    train = night_paired.source_fit(data)
    inputs = {}
    for section in night_paired.SECTIONS:
        obs, xy, x = night_paired.load_rna(data, section, extra=extra)
        prior = ranks(night_paired.forecast(train, xy, x)["multiscale"])
        inputs[section] = obs, xy, x, prior
    records = []
    for section, (obs, xy, x, prior) in inputs.items():
        tissue, _, acc = night_paired.SECTIONS[section]
        path = night_paired.path_for(data, f"{acc}_{section}_Protein.h5ad", extra)
        with h5py.File(path, "r") as h:
            read = panel_reader(h, obs, xy)
            for mask in MASKS:
                frame = section_replay(xy, x, prior, read, mask, repeats)
                records.append(frame.assign(tissue=tissue, section=section, mask=mask))
                print("Scored", section, mask, repeats, flush=True)
    return pd.concat(records, ignore_index=True)


def summarize(frame):
    keys = ["tissue", "mask"]
    arm = ["policy", "sites", "model"]
    levels = keys + ["section"] + arm
    targets = frame.groupby(levels, as_index=False)[external.markers].mean()
    individual = frame.assign(rho=frame[external.markers].mean(axis=1))
    sections = individual.groupby(levels, as_index=False).rho.mean()
    summary = sections.groupby(keys + arm, as_index=False).rho.mean()
    grouped = individual.groupby(keys + ["repeat"] + arm).rho.mean().unstack(arm)
    rows = []
    for (tissue, mask), scores in grouped.groupby(keys):
        for name, control in CONTROLS.items():
            d = scores[PRIMARY] - scores[control]
            rows.append(
                (
                    tissue,
                    mask,
                    name,
                    d.mean(),
                    len(d),
                    int((d > 0).sum()),
                    d.quantile(0.1),
                    d.quantile(0.9),
                )
            )
    paired = pd.DataFrame(
        rows, columns=keys + ["versus", "gain", "masks", "wins", "p10", "p90"]
    )
    progress = []
    for (tissue, mask), scores in grouped.groupby(keys):
        zero = scores[BASE].mean()
        end = scores["coverage", 120, "full"].mean()
        gap = end - zero
        for n in BUDGETS:
            rho = scores["coverage", n, "full"].mean()
            progress.append(
                (
                    tissue,
                    mask,
                    n,
                    rho,
                    zero,
                    rho - zero,
                    gap,
                    (rho - zero) / gap if gap > 0 else np.nan,
                )
            )
    curve = pd.DataFrame(
        progress,
        columns=keys + ["sites", "rho", "zero", "gain", "gain_120", "fraction_of_120"],
    )
    return {
        "summary": summary,
        "sections": sections,
        "targets": targets,
        "paired": paired,
        "curve": curve,
    }


def decision(sections):
    by_section = (
        sections[sections.tissue == "tonsil"]
        .set_index(["mask", "section", "policy", "sites", "model"])
        .rho.unstack(["policy", "sites", "model"])
    )
    gain = by_section[PRIMARY] - by_section[BASE]
    if set(gain.index) != {(m, s) for m in MASKS for s in ("A1_TNSL", "D1_TNSL")}:
        raise ValueError("Each tonsil section must be scored in both mask types")
    return bool((gain > 0).all() and (gain.groupby("mask").mean() >= 0.020).all())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument(
        "--extra", type=Path, help="Separate folder for the six supplementary inputs"
    )
    p.add_argument("--out", type=Path, default=Path("runs/night/bridge"))
    p.add_argument("--repeats", type=int, default=REPEATS)
    args = p.parse_args()
    if not 1 <= args.repeats <= REPEATS:
        p.error("Use 1 to 128 masks per section and regime")
    result = summarize(replay(args.data, args.extra, args.repeats))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in result.items():
        table.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    print(result["paired"].to_string(index=False))
    if args.repeats == REPEATS:
        print("Primary threshold passed", decision(result["sections"]))


if __name__ == "__main__":
    main()
