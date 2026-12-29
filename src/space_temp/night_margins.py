"""Separate protein abundance from probe pairing in the Sprox-seq benchmark."""

import argparse
import gzip
import itertools
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import hypergeom, random_table

from . import download, links, night_rna, sweep_links, transfer
from .transfer import panel, ranks

PAIRS = tuple(itertools.permutations(panel, 2))
PAIR_NAMES = ["/".join(pair) for pair in PAIRS]
SOURCES = ("observed", "randomized")
MODELS = ("local", "multiscale")
PENALTY = 0.005
DRAWS = 12
PAIR_SEED = 510927
TIE_SEED = 179500


def layout(labels):
    """Restore the directed grid using the probe-label corrections in transfer.prox."""
    fixes = {"VCAM1_B": "CD40_A", "CD29_B": "CD279_A", "LFA1_B": "CD11a_A"}

    def clean(value):
        value = value.replace("_A", "").replace("_B", "")
        return "PD1" if value == "CD279" else value

    pairs = []
    for label in labels:
        a, b = label.split(":")
        a = fixes.get(a, a)
        if a.endswith("_B") or b.endswith("_A") or "HLADPRQ" in label:
            continue
        pairs.append((clean(a), clean(b)))
    names = sorted({a for a, _ in pairs})
    indices = {pair: i for i, pair in enumerate(pairs)}
    grid = list(itertools.product(names, names))
    if len(indices) != len(pairs) or set(indices) != set(grid):
        raise ValueError("Missing or repeated directed probe pair")
    return names, [indices[pair] for pair in grid]


def counts(archive, field):
    """Read the spot-ordered integer tables and check alignment against the benchmark."""
    suffix = field.name + "-PLA_count_matrix.txt.gz"
    item = next(key for key in archive.getnames() if key.endswith(suffix))
    with gzip.open(archive.extractfile(item)) as f:
        names, order = layout(pd.read_csv(f, sep="\t", usecols=[0]).iloc[:, 0])
    xy, raw, incidence = transfer.prox(archive, field.name)
    if len(names) != 32 or not np.array_equal(xy, field.xy):
        raise ValueError("Unexpected probe set or spot alignment")
    if (
        not np.isfinite(raw).all()
        or np.any(raw < 0)
        or not np.all(raw == np.floor(raw))
    ):
        raise ValueError("Expected nonnegative integer counts")
    marker_ids = [names.index(marker) for marker in panel]
    expected = np.eye(len(names), dtype=int)[marker_ids]
    if not np.array_equal(
        incidence[:, order].reshape(len(panel), 32, 32),
        expected[:, :, None] + expected[:, None, :],
    ):
        raise ValueError("Probe assignment disagrees with original benchmark")
    return raw[order].T.reshape(-1, 32, 32).astype(np.int64), marker_ids


def abundance(tables, ids):
    """A same-marker pair contributes once to each endpoint."""
    n = tables.sum(axis=(1, 2))
    if (n <= 0).any():
        raise ValueError("Cannot calculate fractions at an empty spot")
    return (tables.sum(axis=2)[:, ids] + tables.sum(axis=1)[:, ids]) / n[:, None]


def randomize(tables, rng):
    """One conditional draw per spot. Preserve all row totals and column totals."""
    result = np.empty_like(tables)
    for i, grid in enumerate(tables):
        result[i] = random_table.rvs(
            grid.sum(axis=1), grid.sum(axis=0), random_state=rng, method="patefield"
        )
    for axis in (1, 2):
        if not np.array_equal(tables.sum(axis=axis), result.sum(axis=axis)):
            raise ValueError("A probe total changed")
    return result


def percentile(k, n, a, b):
    """Left edge and probability mass for the observed discrete count."""
    left = hypergeom.cdf(k - 1, n, a, b)
    mass = hypergeom.pmf(k, n, a, b)
    if not np.isfinite(left).all() or not np.isfinite(mass).all():
        raise ValueError("Invalid pairing distribution")
    return left, mass


def bins(x, levels):
    return np.floor((ranks(x) + 0.5) * levels).astype(int)


def pair_targets(observed, randomized, ids):
    """Only targets and scoring strata use paired-probe measurements."""
    endpoints = dict(zip(panel, ids, strict=True))
    i = [endpoints[a] for a, _ in PAIRS]
    j = [endpoints[b] for _, b in PAIRS]
    n = observed.sum(axis=(1, 2))[:, None]
    a = observed.sum(axis=2)[:, i]
    b = observed.sum(axis=1)[:, j]
    strata = bins(a / n, 5) + 5 * bins(b / n, 5) + 25 * bins(n, 4)
    out = {}
    for source, data in zip(SOURCES, (observed, randomized), strict=True):
        k = data[:, i, j]
        out[source] = {
            "abundance": abundance(data, ids),
            "frequency": k / n,
            "percentile": percentile(k, n, a, b),
        }
    return out, strata


def features(xy, x):
    """The predictors need only spot coordinates and 22 RNA abundances."""
    q = ranks(x)
    dist, idx = cKDTree(xy).query(xy, k=min(60, len(xy)))
    dist = dist[:, 1:] / np.median(dist[:, 1])
    means = []
    for width in (0.69, 1.45, 2.75):
        weights = np.exp(-0.5 * (dist / width) ** 2)
        means.append(night_rna.smoother(idx[:, 1:], weights) @ q)
    return {"local": q, "multiscale": np.column_stack([q, *means])}


def prepare(archive, field, rng):
    original, ids = counts(archive, field)
    alt = randomize(original, rng)
    targets, strata = pair_targets(original, alt, ids)
    if any(not np.array_equal(targets[key]["abundance"], field.y) for key in SOURCES):
        raise ValueError("The original abundance target changed")
    n = original.sum(axis=(1, 2))
    variation = np.abs(original - alt).sum(axis=(1, 2)) / (2 * n)
    pairs = original[:, ids, :][:, :, ids][:, ~np.eye(len(ids), dtype=bool)]
    stats = {
        "section": field.name,
        "spots": len(n),
        "unchanged_targets": field.y.size,
        "median_total_variation": np.median(variation),
        "median_pair_count": np.median(np.median(pairs, axis=0)),
        "median_nonzero_fraction": np.median((pairs > 0).mean(axis=0)),
    }
    return targets, strata, stats


def forecasts(maps, donors, truth):
    """Fit separately in each donor. Only source-donor targets enter a regression."""
    for held in sorted(set(donors.values())):
        train = [(maps[name], truth[name]) for name in maps if donors[name] != held]
        test = [name for name in maps if donors[name] == held]
        if not train or not test:
            raise ValueError("Need disjoint training and test donors")
        inputs = [maps[name] for name in test]
        for model in MODELS:
            predictions = sweep_links.predict(train, inputs, (model, PENALTY))
            for name, pred in zip(test, predictions, strict=True):
                yield model, name, ranks(pred)


def demean(z, groups):
    """Subtract each pair's own stratum means from the whole-image ranks."""
    if z.shape != groups.shape or np.any(groups < 0) or np.any(groups >= 100):
        raise ValueError("Expected one of 100 groups for each spot and pair")
    index = groups + 100 * np.arange(z.shape[1])[None, :]
    sums = np.bincount(index.ravel(), weights=z.ravel())
    sizes = np.bincount(index.ravel())
    return z - (sums / np.maximum(1, sizes))[index]


def correlate(p, y):
    scale = np.linalg.norm(p, axis=0) * np.linalg.norm(y, axis=0)
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Constant or invalid ranking would change the target set")
    return np.sum(p * y, axis=0) / scale


def score(maps, donors, targets, strata, metric, source, draw, jitter=None):
    truth = {}
    for name, section in targets.items():
        values = section[source][metric]
        if metric == "percentile":
            left, mass = values
            values = np.clip(left + jitter[name] * mass, 0, 1)
        truth[name] = ranks(values)
    for model, name, pred in forecasts(maps, donors, truth):
        y = truth[name]
        labels = panel if metric == "abundance" else PAIR_NAMES
        raw = correlate(pred, y)
        within = np.full(len(labels), np.nan)
        if metric != "abundance":
            g = strata[name]
            within = correlate(demean(pred, g), demean(y, g))
        for target, rho, partial in zip(labels, raw, within, strict=True):
            yield {
                "metric": metric,
                "source": source,
                "model": model,
                "draw": draw,
                "donor": donors[name],
                "section": name,
                "target": target,
                "rho": rho,
                "within": partial,
            }


def summarize(scores):
    """Average images and tie draws within donor, donors within target, then median."""
    keys = ["metric", "source", "model"]
    pairs = scores[scores.metric.ne("abundance")]
    values = ["rho", "within"]
    by_donor = pairs.groupby(keys + ["donor", "target"])[values].mean()
    by_pair = by_donor.groupby(keys + ["target"]).mean()
    per_draw = (
        pairs[pairs.metric.eq("percentile")]
        .groupby(keys + ["draw", "donor", "target"])[values]
        .mean()
        .groupby(keys + ["draw", "target"])
        .mean()
        .groupby(keys + ["draw"])
        .median()
    )
    abundance_scores = (
        scores[scores.metric.eq("abundance")]
        .groupby(keys + ["donor", "target"])
        .rho.mean()
        .groupby(keys + ["target"])
        .mean()
        .groupby(keys)
        .median()
    )
    return {
        "abundance": abundance_scores.reset_index(),
        "summary": by_pair.groupby(keys).median().reset_index(),
        "donors": by_donor.groupby(keys + ["donor"]).median().reset_index(),
        "pairs": by_pair.reset_index(),
        "draws": per_draw.reset_index(),
    }


def evaluate(data):
    fields, _ = night_rna.load(data)
    rng = np.random.default_rng(PAIR_SEED)
    maps, donors, targets, strata, sections = {}, {}, {}, {}, []
    with tarfile.open(data / "stonsil.tar") as archive:
        for f in fields:
            maps[f.name] = features(f.xy, f.rna(np.arange(len(links.genes))))
            donors[f.name] = f.donor
            targets[f.name], strata[f.name], stats = prepare(archive, f, rng)
            sections.append(stats)
    rows = []
    for source in SOURCES:
        for metric in ("abundance", "frequency"):
            rows.extend(score(maps, donors, targets, strata, metric, source, 0))
    for draw in range(DRAWS):
        rng = np.random.default_rng(TIE_SEED + draw)
        jitter = {
            name: rng.random(section["observed"]["frequency"].shape)
            for name, section in targets.items()
        }
        for source in SOURCES:
            rows.extend(
                score(maps, donors, targets, strata, "percentile", source, draw, jitter)
            )
    return {"sections": pd.DataFrame(sections), **summarize(pd.DataFrame(rows))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs/night/margins"))
    parser.add_argument(
        "--fetch", action="store_true", help="Fetch just the tonsil archive"
    )
    args = parser.parse_args()
    if args.fetch:
        args.data.mkdir(parents=True, exist_ok=True)
        download.fetch(args.data / "stonsil.tar", download.manifest()["stonsil.tar"])
    tables = evaluate(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    print(tables["sections"].to_string(index=False))
    print(tables["summary"].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
