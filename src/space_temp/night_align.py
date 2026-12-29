"""Test whether RNA covariance at each spatial scale transfers across donors."""

import argparse
import hashlib
import tempfile
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from . import cognate_control as tile
from . import night_balance as old
from . import sweep_links as base
from .links import genes
from .transfer import panel, ranks

CUTS = {
    "64_8": (64, 8),
    "32_4": (32, 4),
    "128_32_8_2": (128, 32, 8, 2),
    "all": (),
}
CODE = ("rank", "log", "both")
ALPHAS = (0.15, 0.50, 0.85)
PENALTIES = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
SEEDS = (71, 173, 349)
PREVIOUS = {"overall": 0.70764110, "A+B": 0.71155373, "D": 0.73106034}


@dataclass(frozen=True)
class Spec:
    partition: str
    signal: str
    alpha: float

    @property
    def family(self):
        if self.partition == "all":
            return "one_band"
        return "aligned" if self.alpha else "unadjusted"


SPECS = tuple(
    Spec(group, signal, alpha)
    for group, signal in product(CUTS, CODE)
    for alpha in (ALPHAS if group == "all" else (*ALPHAS, 0.0))
)


@dataclass(frozen=True)
class Geometry:
    modes: np.ndarray
    degree: np.ndarray


@dataclass(frozen=True)
class Inputs:
    """Spatial basis and allowed RNA coefficients only."""

    modes: np.ndarray
    features: dict[str, np.ndarray]
    representatives: np.ndarray


def laplacian(xy):
    """Symmetric weighted graph, excluding the spot itself."""
    n = len(xy)
    d, j = cKDTree(xy).query(xy, k=13, workers=1)
    if n < 13 or (d[:, 1] <= 0).any():
        raise ValueError("Need 13 distinct sites")
    w = np.exp(-0.5 * (d[:, 1:] / np.median(d[:, 1])) ** 2)
    g = csr_matrix((w.ravel(), j[:, 1:].ravel(), np.arange(n + 1) * 12), shape=(n, n))
    g = g.maximum(g.T)
    degree = np.asarray(g.sum(axis=1)).ravel()
    matrix = g.toarray(order="F")
    matrix *= -1
    matrix[np.diag_indices(n)] += degree
    return matrix, degree


def geometry(xy, cache):
    """One disk-backed eigenbasis per unique map in a private temporary directory."""
    key = hashlib.sha256(np.asarray(xy, dtype="<f8").tobytes()).hexdigest()
    modes = cache / f"{key}.npy"
    degrees = cache / f"{key}-degree.npy"
    if not modes.exists():
        matrix, degree = laplacian(xy)
        # Move the constant eigenvalue to -1 so that it is unambiguous
        # even for disconnected graphs. Other eigenvectors are unchanged.
        matrix -= 1.0 / len(xy)
        values, q = eigh(matrix, driver="evd", overwrite_a=True, check_finite=False)
        if not np.isclose(values[0], -1.0) or not np.allclose(q[:, 0], q[0, 0]):
            raise ValueError("Failed to separate the constant pattern")
        np.save(modes, q[:, 1:])
        np.save(degrees, degree)
    return Geometry(np.load(modes, mmap_mode="r"), np.load(degrees))


def inputs(xy, x, cache):
    if x.shape != (len(xy), len(genes)) or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Need the original nonnegative RNA proportions")
    q = geometry(xy, cache).modes
    log = np.log1p(x / np.maximum(x.mean(axis=0), 1e-15))
    rank = base.standardize(ranks(x)) * np.sqrt(12)
    log = base.standardize(log) * np.sqrt(12)
    coefficients = q.T @ np.column_stack([rank, log])
    _, first, group = np.unique(x, axis=0, return_index=True, return_inverse=True)
    return Inputs(
        q,
        {
            "rank": coefficients[:, : len(genes)],
            "log": coefficients[:, len(genes) :],
            "both": coefficients,
        },
        first[group.ravel()],
    )


def split(m, partition, shuffle=None):
    cuts = [m // d for d in CUTS[partition]]
    if np.min(np.diff([0, *cuts, m])) <= 0:
        raise ValueError("Not enough spatial modes for this partition")
    ids = (
        np.arange(m)
        if shuffle is None
        else np.random.default_rng(shuffle).permutation(m)
    )
    return np.split(ids, cuts)


def whitening(x, alpha, rotate=None):
    """Preserve rank. A control assigns the same gains to unrelated axes."""
    p = x.shape[1]
    if alpha == 0:
        return np.eye(p)
    if not 0 < alpha < 1:
        raise ValueError("Covariance weight must be between zero and one")
    gram = x.T @ x
    power = np.trace(gram) / p
    if power <= 0:
        return np.eye(p)
    values, axes = np.linalg.eigh(gram / power)
    if rotate is not None:
        axes = np.linalg.qr(np.random.default_rng(rotate).normal(size=(p, p)))[0]
    gains = 1 / np.sqrt(1 - alpha + alpha * np.maximum(values, 0))
    return (axes * gains) @ axes.T


def bands(observed, spec, shuffle=None, rotate=None):
    n = len(observed.modes)
    coeff = observed.features[spec.signal]
    components = []
    for ix in split(n - 1, spec.partition, shuffle):
        v = coeff[ix]
        a = v @ whitening(v, spec.alpha, rotate)
        scale = np.linalg.norm(a) / np.sqrt(n * a.shape[1])
        components.append((ix, a / scale if scale > 0 else a))
    return components


def regress(train, targets, penalties):
    """Compute the ridge path in each disjoint band. Labels are source coefficients."""
    weights = []
    for band in zip(*train, strict=True):
        gram = 0.0
        cross = 0.0
        for (ix, v), y in zip(band, targets, strict=True):
            # A complete map of n spots has n-1 nonconstant modes.
            w = 1.0 / ((len(y) + 1) * len(train))
            gram = gram + (v.T @ v) * w
            cross = cross + (v.T @ y[ix]) * w
        identity = np.eye(len(gram))
        weights.append(
            np.column_stack(
                [np.linalg.solve(gram + p * identity, cross) for p in penalties]
            )
        )
    return weights


def reconstruct(observed, parts, weights):
    """Predicted ranks in map coordinates, before the final vote over configurations."""
    q = observed.modes
    coeff = np.empty((q.shape[1], weights[0].shape[1]))
    for (idx, v), beta in zip(parts, weights, strict=True):
        coeff[idx] = v @ beta
    pred = (q @ coeff).reshape(len(q), -1, len(panel))
    # With one band the full orthogonal transform cancels. Two identical
    # RNA profiles have identical forecasts. Do not let floating-point
    # projection errors assign distinct ranks to those ties.
    return pred[observed.representatives] if len(parts) == 1 else pred


def validate(source, cache, specs=SPECS):
    blocks = base.inner_fields(source)
    maps = [inputs(f.xy, f.x, cache) for f in blocks]
    labels = [ranks(f.y) for f in blocks]
    projected = [m.modes.T @ y for m, y in zip(maps, labels, strict=True)]
    scores = []
    for spec in specs:
        designs = [bands(m, spec) for m in maps]
        folds = []
        for i, m in enumerate(maps):
            weights = regress(
                designs[:i] + designs[i + 1 :],
                projected[:i] + projected[i + 1 :],
                PENALTIES,
            )
            pred = reconstruct(m, designs[i], weights)
            folds.append([base.spearman(a, labels[i]) for a in pred.transpose(1, 0, 2)])
        scores.append(np.mean(folds, axis=0))
    return np.stack(scores)


def choices(scores, specs=SPECS):
    """One penalty per configuration, then five configurations per family."""
    if (
        scores.shape != (len(specs), len(PENALTIES), len(panel))
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Incomplete source validation grid")
    med = np.median(scores, axis=2)
    best = med.argmax(axis=1)
    result = {}
    for family in ("aligned", "unadjusted", "one_band"):
        ids = [i for i, s in enumerate(specs) if s.family == family]
        ordered = sorted(ids, key=lambda i: -med[i, best[i]])
        if len(ordered) < 5:
            raise ValueError("Need five distinct configurations")
        result[family] = [(i, best[i]) for i in ordered[:5]]
    return result


def grid_tables(held, scores, picked):
    rows = []
    for i, s in enumerate(SPECS):
        for j, penalty in enumerate(PENALTIES):
            v = scores[i, j]
            rows.append(
                dict(
                    held=held,
                    family=s.family,
                    config=i,
                    **vars(s),
                    penalty=penalty,
                    inner=np.median(v),
                    **dict(zip(panel, v, strict=True)),
                )
            )
    selected = [
        dict(rows[i * len(PENALTIES) + j], position=k)
        for group in picked.values()
        for k, (i, j) in enumerate(group, 1)
    ]
    return pd.DataFrame(rows), pd.DataFrame(selected)


def ensemble(
    train,
    test,
    targets,
    picked,
    *,
    identity=False,
    shuffle=None,
    rotate=None,
    specs=SPECS,
):
    """Use fixed source choices. Matched controls keep duplicate votes if settings coincide."""
    total = [np.zeros((len(m.modes), len(panel))) for m in test]
    for i, j in picked:
        spec = specs[i]
        if identity:
            spec = replace(spec, alpha=0.0)
        data = [bands(m, spec, shuffle, rotate) for m in train]
        fitted = regress(data, targets, [PENALTIES[j]])
        for vote, m in zip(total, test, strict=True):
            pred = reconstruct(m, bands(m, spec, shuffle, rotate), fitted)[:, 0, :]
            # Double ranks are exact integers even with ties. All maps have five votes.
            vote += 2 * rankdata(pred, axis=0)
    return total


def prior(source, queries):
    """Recompute both earlier predictors, keeping only the shared pair selection."""
    previous = old.original(source, queries)
    specs = [s for s in old.SPECS if s.family == "pair"]
    scores = old.validate(source, specs)
    common = np.median(scores, axis=1)
    top = []
    used = set()
    for i in np.argsort(-common, kind="stable"):
        s = specs[i]
        if s.config in used:
            continue
        top.append(s)
        used.add(s.config)
        if len(top) == 5:
            break
    picks = {("shared", m): top for m in panel}
    paired = old.fit_selected(source, queries, picks)
    return {"original": previous, "prior_pair": [table["shared"] for table in paired]}


def forecast(fields, held, cache):
    source = [f for f in fields if f.donor != held]
    queries = [old.Query(f.name, f.xy, f.x) for f in fields if f.donor == held]
    if (
        not queries
        or len({f.donor for f in source}) != 1
        or {f.name for f in source} & {q.name for q in queries}
    ):
        raise ValueError("Expected one training donor and disjoint test images")
    estimates = prior(source, queries)
    print(f"{held}: prior estimators complete", flush=True)
    scores = validate(source, cache)
    selected = choices(scores)
    grid, selection = grid_tables(held, scores, selected)
    print(f"{held}: source validation complete", flush=True)
    train = [inputs(f.xy, f.x, cache) for f in source]
    test = [inputs(q.xy, q.x, cache) for q in queries]
    y = [m.modes.T @ ranks(f.y) for m, f in zip(train, source, strict=True)]
    for method, picks in selected.items():
        estimates[method] = ensemble(train, test, y, picks)
    primary = selected["aligned"]
    estimates["identity"] = ensemble(train, test, y, primary, identity=True)
    for seed in SEEDS:
        estimates[f"rotated_{seed}"] = ensemble(train, test, y, primary, rotate=seed)
        estimates[f"shuffled_{seed}"] = ensemble(train, test, y, primary, shuffle=seed)
    estimates["blend"] = [
        2 * rankdata(a, axis=0) + 2 * rankdata(b, axis=0)
        for a, b in zip(estimates["aligned"], estimates["original"], strict=True)
    ]
    by_map = {
        q.name: {m: values[j] for m, values in estimates.items()}
        for j, q in enumerate(queries)
    }
    return grid, selection, by_map


def correlate(x, y):
    """Pearson comparison of centered map components, without ranking a second time."""
    a = x - x.mean(axis=0)
    b = y - y.mean(axis=0)
    denominator = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    if (denominator <= 0).any():
        raise ValueError("Constant spatial component")
    return np.sum(a * b, axis=0) / denominator


def projection(q, x):
    return q @ (q.T @ x)


def composition(x):
    q = ranks(x)

    def average(names):
        return q[:, [genes.index(g) for g in names]].mean(axis=1)

    return average(["MS4A1", "CD79A", "CD19"]) - average(
        ["CD3D", "CD3E", "CD4", "CD8A"]
    )


def diagnose(f, estimates, cache):
    """Outcome-only diagnostics. Compare the smoothest modes with equal-rank controls."""
    g = geometry(f.xy, cache)
    q = g.modes
    count = q.shape[1] // 32
    low = q[:, :count]
    alternatives = [
        q[:, np.random.default_rng(k).permutation(q.shape[1])[:count]] for k in SEEDS
    ]
    y = ranks(f.y)
    power = (y * y).sum(axis=0)
    coarse = projection(low, y)
    random = [projection(a, y) for a in alternatives]
    context = projection(low, np.column_stack([composition(f.x), g.degree]))
    molecular = correlate(coarse, context[:, [0]])
    density = correlate(coarse, context[:, [1]])
    actual = (coarse * coarse).sum(axis=0) / power
    expected = np.mean([(v * v).sum(axis=0) / power for v in random], axis=0)
    facts = []
    rows = []
    for j, marker in enumerate(panel):
        facts.append(
            {
                "held": f.donor,
                "field": f.name,
                "marker": marker,
                "spots": len(y),
                "modes": count,
                "energy": actual[j],
                "random_energy": expected[j],
                "rna": molecular[j],
                "degree": density[j],
            }
        )
    block = tile.tiles(f.xy)
    for key, pred in estimates.items():
        a = ranks(pred)
        p = projection(low, a)
        full = correlate(a, y)
        # Additive decomposition of Spearman using the full-map denominator.
        # The two partial correlations below have their own denominators instead.
        denom = np.sqrt((a * a).sum(axis=0) * power)
        broad_term = (p * coarse).sum(axis=0) / denom
        detail_term = ((a - p) * (y - coarse)).sum(axis=0) / denom
        random_term = np.mean([(a * r).sum(axis=0) / denom for r in random], axis=0)
        if not np.allclose(broad_term + detail_term, full, atol=1e-10, rtol=0):
            raise ValueError("Orthogonal terms failed to recover the full correlation")
        smooth = correlate(p, coarse)
        remaining = correlate(a - p, y - coarse)
        control = np.mean(
            [
                correlate(a - projection(m, a), y - r)
                for m, r in zip(alternatives, random, strict=True)
            ],
            axis=0,
        )
        method = key.split("_")[0] if key.startswith(("rotated_", "shuffled_")) else key
        for j, marker in enumerate(panel):
            rows.append(
                {
                    "held": f.donor,
                    "field": f.name,
                    "method": method,
                    "run": key,
                    "marker": marker,
                    "rho": full[j],
                    "within_tile": tile.score(pred[:, j], f.y[:, j], block),
                    "smooth": smooth[j],
                    "detail": remaining[j],
                    "random_detail": control[j],
                    "smooth_term": broad_term[j],
                    "detail_term": detail_term[j],
                    "random_term": random_term[j],
                }
            )
    return rows, facts


def contributions(fields):
    """Average seeds, then images, donors and markers with equal weights."""
    keys = ["held", "field", "method", "marker"]
    marker_terms = (
        fields.groupby(keys)[["rho", "smooth_term", "detail_term", "random_term"]]
        .mean()
        .groupby(["held", "method", "marker"])
        .mean()
        .groupby(["method", "marker"])
        .mean()
    )
    # The broad component contributes a signed term to the full rank correlation.
    # Divide after averaging, rather than averaging marker ratios.
    terms = marker_terms.groupby("method").mean()
    for table in (terms, marker_terms):
        table["smooth_share"] = table.smooth_term / table.rho.where(
            table.rho.abs() > 1e-10
        )
    return terms, marker_terms


def summarize(rows, diagnostics):
    fields = pd.DataFrame(rows)
    cols = ["rho", "within_tile", "smooth", "detail", "random_detail"]
    keys = ["held", "field", "method", "marker"]
    by_image = fields.groupby(keys)[cols].mean()
    terms, marker_terms = contributions(fields)
    components = pd.DataFrame(diagnostics)
    indicators = (
        components.groupby(["held", "marker"])[
            ["energy", "random_energy", "rna", "degree"]
        ]
        .mean()
        .groupby("marker")
        .mean()
    )
    by_donor = by_image.groupby(["held", "method", "marker"]).mean()
    targets = by_donor.groupby(["method", "marker"]).mean()
    medians = by_donor.groupby(["held", "method"]).median()
    summary = targets.groupby("method").median().rename(columns={"rho": "overall"})
    summary["average"] = targets.rho.groupby("method").mean()
    for donor in ("A+B", "D"):
        summary[donor] = medians.loc[donor, "rho"]
    for method, reference in [("original", old.REFERENCE), ("prior_pair", PREVIOUS)]:
        for k, v in reference.items():
            if abs(summary.loc[method, k] - v) > 5.01e-9:
                raise ValueError(f"{method} comparator changed on {k}")
    contrasts = []
    for hypothesis, methods in [
        ("goal", ["original"]),
        ("covariance", ["identity", "unadjusted", "rotated"]),
        ("scale", ["one_band", "shuffled"]),
    ]:
        for method in methods:
            diff = (
                summary.loc["aligned", list(old.REFERENCE)]
                - summary.loc[method, list(old.REFERENCE)]
            )
            margin = (
                summary.loc["aligned", "overall"] >= old.THRESHOLD
                if hypothesis == "goal"
                else diff["overall"] >= 0.005
            )
            contrasts.append(
                dict(
                    test=hypothesis,
                    against=method,
                    **diff.to_dict(),
                    passed=bool(margin and diff["A+B"] > 0 and diff["D"] > 0),
                )
            )
    return {
        "fields": fields,
        "components": components,
        "indicators": indicators.reset_index(),
        "terms": terms.reset_index(),
        "marker_terms": marker_terms.reset_index(),
        "donors": by_donor.reset_index(),
        "targets": targets.reset_index(),
        "medians": medians.reset_index(),
        "summary": summary.reset_index(),
        "decisions": pd.DataFrame(contrasts),
    }


def run(fields, cache):
    grids = []
    chosen = []
    hashes = []
    predictions = {}
    for held in ("D", "A+B"):
        grid, selection, pred = forecast(fields, held, cache)
        grids.append(grid)
        chosen.append(selection)
        predictions.update(pred)
        for name, table in pred.items():
            for method, x in table.items():
                hashes.append(
                    {
                        "held": held,
                        "field": name,
                        "model": method,
                        "spots": len(x),
                        "sha256": old.fingerprint(x),
                    }
                )
        print(f"{held}: forecast ranks finalized", flush=True)
    rows = []
    diagnostics = []
    for f in fields:
        a, b = diagnose(f, predictions[f.name], cache)
        rows.extend(a)
        diagnostics.extend(b)
    return {
        "grid": pd.concat(grids, ignore_index=True),
        "choices": pd.concat(chosen, ignore_index=True),
        "predictions": pd.DataFrame(hashes),
        **summarize(rows, diagnostics),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/night/align"))
    args = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="night-align-") as tmp:
        results = run(old.load(args.data), Path(tmp))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in results.items():
        table.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    print(results["summary"].to_string(index=False))
    print(results["decisions"].to_string(index=False))


if __name__ == "__main__":
    main()
