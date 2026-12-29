"""Check whether local protein variation survives splitting paired counts."""

import argparse
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import cognate_control as tiles
from . import night_align as graph
from . import night_balance as models
from . import night_margins as probes
from . import sweep_links as base
from .download import manifest, verify_file
from .links import genes
from .transfer import panel, ranks

DRAWS = 24
SEED = 935113
PRIMARY = ("detail", "joint")
METRICS = ["matched", "nearby", "constant", "opposite"]


@dataclass(frozen=True)
class Section:
    field: base.Field
    depth: np.ndarray
    pairs: np.ndarray


def compress(tables, ids):
    """Preserve the eight scored probe identities and pool the rest."""
    if len(set(ids)) != len(panel) or len(ids) != len(panel):
        raise ValueError("Need exactly one index per marker")
    labels = np.full(tables.shape[1], len(panel))
    labels[ids] = np.arange(len(panel))
    assignment = np.eye(len(panel) + 1, dtype=np.int64)[labels]
    return assignment.T @ tables @ assignment


def load(data):
    file = data / "stonsil.tar"
    verify_file(file, manifest()[file.name])
    sections = []
    with tarfile.open(file) as archive:
        for name in ("A1", "B1", "D1"):
            xy, x, d, y = tiles.read_counts(archive, name)
            field = base.Field(
                name, "D" if name == "D1" else "A+B", xy, tiles.scaled(x, d, False), y
            )
            tables, ids = probes.counts(archive, field)
            pairs = compress(tables, ids)
            if not np.array_equal(
                probes.abundance(pairs, np.arange(len(panel))), field.y
            ):
                raise ValueError("Probe aggregation changed the measured target")
            sections.append(Section(field, d, pairs))
    if sum(len(s.field.xy) for s in sections) != 9087 or len(genes) != 22:
        raise ValueError("Section sizes or panel changed")
    return sections


def original(fields, reference):
    """Refit on one donor. Verify published forecasts before the split diagnostic."""
    hashes = (
        reference.loc[reference.model == "original"].set_index(["held", "field"]).sha256
    )
    predictions = {}
    for held in ("D", "A+B"):
        train = [f for f in fields if f.donor != held]
        queries = [models.Query(f.name, f.xy, f.x) for f in fields if f.donor == held]
        if not queries or len({f.donor for f in train}) != 1:
            raise ValueError("Need both donors")
        forecasts = models.original(train, queries)
        for q, pred in zip(queries, forecasts, strict=True):
            if models.fingerprint(pred) != hashes.loc[held, q.name]:
                raise ValueError(f"Original forecast changed on {q.name}")
            predictions[q.name] = ranks(pred)
    return predictions


def swap(tiles, counts):
    """Within each tile pair by depth. Cycle the final three if necessary."""
    out = np.arange(len(tiles))
    for k in np.unique(tiles):
        ix = np.flatnonzero(tiles == k)
        ix = ix[np.argsort(counts[ix], kind="stable")]
        if len(ix) == 1:
            continue
        if len(ix) % 2 == 1:
            out[ix[-3:]] = np.roll(ix[-3:], 1)
            ix = ix[:-3]
        out[ix[::2]] = ix[1::2]
        out[ix[1::2]] = ix[::2]
    return out


def split(tables, rng):
    first = rng.binomial(tables, 0.5)
    second = tables - first
    if np.any(first.sum(axis=(1, 2)) == 0) or np.any(second.sum(axis=(1, 2)) == 0):
        raise ValueError("Empty half at a spot")
    return first, second


def constant(half, distribution, rng):
    """Preserve each spot's number of pairs with shared pair probabilities."""
    totals = half.sum(axis=(1, 2))
    return rng.multinomial(totals, distribution.ravel()).reshape(half.shape)


def fractions(half):
    left = half.sum(axis=2)[:, :-1]
    right = half.sum(axis=1)[:, :-1]
    depth = half.sum(axis=(1, 2))[:, None]
    return (left + right) / depth, left / depth, right / depth


def maps(tables, distribution, rng):
    a, b = split(tables, rng)
    x, x1, x2 = fractions(a)
    y, y1, y2 = fractions(b)
    nx = fractions(constant(a, distribution, rng))[0]
    ny = fractions(constant(b, distribution, rng))[0]
    # Each ordered comparison uses disjoint pairs. Rank each map independently.
    return ranks(np.stack([x, y, nx, ny, x1, y2, x2, y1], axis=2))


def spatial(x, basis, block):
    """Apply each scale transform to outcomes and adjustment variables alike."""
    matrix = x.reshape(len(x), -1)
    broad = graph.projection(basis, matrix).reshape(x.shape)
    totals = np.zeros((block.max() + 1, matrix.shape[1]))
    np.add.at(totals, block, matrix)
    avg = totals[block] / np.bincount(block)[block, None]
    return {
        "full": x,
        "broad": broad,
        "detail": x - broad,
        "tile": x - avg.reshape(x.shape),
    }


def columns(x):
    """Orthonormal basis for a centered, possibly rank-deficient design."""
    u, s, _ = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
    return u[:, s > np.finfo(float).eps * max(x.shape) * s[0]]


def designs(x):
    n = len(panel)
    z = x[:, n : n + 2]
    depth = columns(z)
    return {
        "none": None,
        "prediction": [columns(x[:, [j]]) for j in range(n)],
        "depth": [depth] * n,
        "joint": [columns(np.column_stack([x[:, j], z])) for j in range(n)],
        "rna": [columns(np.column_stack([x[:, j], x[:, n:]])) for j in range(n)],
    }


def residuals(values, bases):
    """Remove each marker's directions from the two halves independently."""
    if bases is None:
        return values
    return np.stack(
        [
            x - graph.projection(q, x)
            for q, x in zip(bases, values.transpose(1, 0, 2), strict=True)
        ],
        axis=1,
    )


def metrics(res, index):
    pairs = graph.correlate(res[:, :, ::2], res[:, :, 1::2])
    return np.column_stack(
        [
            pairs[:, 0],
            graph.correlate(res[:, :, 0], res[index, :, 1]),
            pairs[:, 1],
            pairs[:, 2:].mean(axis=1),
        ]
    )


def experiment(section, pred, index, cache):
    f = section.field
    q = graph.geometry(f.xy, cache).modes
    basis = q[:, : q.shape[1] // 32]
    total = section.pairs.sum(axis=(1, 2))
    tile = tiles.tiles(f.xy)
    nearby = swap(tile, total)
    adjustments = np.column_stack(
        [pred, ranks(total), ranks(section.depth), ranks(f.x)]
    )
    controls = {k: designs(z) for k, z in spatial(adjustments, basis, tile).items()}
    pooled = section.pairs.sum(axis=0) / total.sum()
    info = {
        "held": f.donor,
        "field": f.name,
        "spots": len(f.xy),
        "median_pairs": np.median(total),
        "min_pairs": total.min(),
        "fixed": (nearby == np.arange(len(total))).sum(),
        "median_swap_distance": np.median(np.linalg.norm(f.xy[nearby] - f.xy, axis=1)),
        "median_depth_change": np.median(np.abs(total[nearby] / total - 1)),
    }
    rows = []
    for draw in range(DRAWS):
        rng = np.random.default_rng([SEED, index, draw])
        vals = maps(section.pairs, pooled, rng)
        for scale, y in spatial(vals, basis, tile).items():
            for name, control in controls[scale].items():
                scores = metrics(residuals(y, control), nearby)
                rows.extend(
                    (f.donor, f.name, marker, scale, name, draw, *v)
                    for marker, v in zip(panel, scores, strict=True)
                )
    return info, pd.DataFrame(
        rows,
        columns=["held", "field", "marker", "scale", "adjustment", "draw", *METRICS],
    )


def primary(df):
    return df[(df.scale == PRIMARY[0]) & (df.adjustment == PRIMARY[1])]


def summarize(rows):
    if not np.isfinite(rows[METRICS]).all().all():
        raise ValueError("Undefined split agreement")
    keys = ["scale", "adjustment"]
    fields = rows.groupby([*keys, "held", "field", "marker"])[METRICS].mean()
    donors = fields.groupby([*keys, "held", "marker"]).mean()
    medians = donors.groupby([*keys, "held"]).median()
    markers = donors.groupby([*keys, "marker"]).mean()
    summary = markers.groupby(keys).median()
    decisions = primary(medians.reset_index()).copy()
    decisions["gap"] = decisions.matched - decisions.nearby
    decisions["passed"] = (
        (decisions.matched >= 0.10)
        & (decisions.gap >= 0.05)
        & (decisions.constant.abs() < 0.05)
    )
    decisions["passed_opposite"] = decisions.passed & (decisions.opposite >= 0.05)
    return {
        "draws": primary(rows),
        "fields": fields.reset_index(),
        "donors": donors.reset_index(),
        "medians": medians.reset_index(),
        "markers": markers.reset_index(),
        "summary": summary.reset_index(),
        "decisions": decisions,
    }


def run(sections, reference, cache):
    pred = original([s.field for s in sections], reference)
    rows = []
    info = []
    for i, s in enumerate(sections):
        rec, df = experiment(s, pred[s.field.name], i, cache)
        rows.append(df)
        info.append(rec)
        print(f"{s.field.name}: {DRAWS} count splits complete", flush=True)
    return {
        "sections": pd.DataFrame(info),
        **summarize(pd.concat(rows, ignore_index=True)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/night/split"))
    p.add_argument(
        "--reference", type=Path, default=Path("results/night/align/predictions.csv")
    )
    args = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="night-split-") as tmp:
        results = run(load(args.data), pd.read_csv(args.reference), Path(tmp))
    args.out.mkdir(parents=True, exist_ok=True)
    for key, table in results.items():
        table.to_csv(args.out / f"{key}.csv", index=False, float_format="%.8f")
    print(results["summary"].to_string(index=False))
    print(results["decisions"].to_string(index=False))


if __name__ == "__main__":
    main()
