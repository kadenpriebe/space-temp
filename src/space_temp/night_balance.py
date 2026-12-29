"""Do within-spot contrasts between RNA signals transfer across tonsil donors?"""

import argparse
import hashlib
import tarfile
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.special import ndtri
from scipy.stats import rankdata

from . import cognate_control as tile
from . import sweep_links as base
from .download import manifest, verify_file
from .links import genes, rna
from .transfer import panel, ranks

SPANS = {"short": ((0.69, 1.45, 2.75), 59), "long": ((1.0, 2.4, 5.0), 159)}
CONSTANTS = (0.25, 2.0)
WEIGHTS = (0.125, 0.5, 2.0)
OUTCOMES = ("rank", "normal")
PENALTIES = (0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)
REFERENCE = {"overall": 0.70607289, "A+B": 0.69675092, "D": 0.73878662}
THRESHOLD = 0.72107289
METHODS = ("pair", "single_gene", "basic", "shared")


@dataclass(frozen=True)
class Query:
    """An unlabeled RNA map. Its name is used for bookkeeping only."""

    name: str
    xy: np.ndarray
    x: np.ndarray


@dataclass(frozen=True)
class Design:
    basic: np.ndarray
    pools: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class Spec:
    family: str
    span: str
    constant: float
    weight: float
    target: str
    penalty: float

    @property
    def geometry(self):
        return self.family, self.span, self.constant

    @property
    def config(self):
        return *self.geometry, self.weight, self.target


def candidates():
    for family in ("pair", "single_gene", "basic"):
        cs = CONSTANTS if family != "basic" else (0.0,)
        ws = WEIGHTS if family != "basic" else (0.0,)
        for values in product(SPANS, cs, ws, OUTCOMES, PENALTIES):
            yield Spec(family, *values)


SPECS = tuple(candidates())


def load(data):
    """Verify the original paired assay and use its exact genes, normalization and order."""
    path = data / "stonsil.tar"
    verify_file(path, manifest()[path.name])
    with tarfile.open(path) as z:
        fields = [
            base.Field(name, "D" if name == "D1" else "A+B", *rna(z, name))
            for name in ("A1", "B1", "D1")
        ]
    if len(genes) != 22 or len(panel) != 8 or sum(len(f.xy) for f in fields) != 9087:
        raise ValueError("RNA panel, protein panel or spot count changed")
    return fields


def scale(x):
    """Cap outliers within each gene, preserving zeros and the original RNA denominator."""
    if not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("Expected nonnegative measured RNA proportions")
    p = np.array([np.quantile(a[a > 0], 0.995) if np.any(a > 0) else 0 for a in x.T])
    capped = np.minimum(x, p)
    mu = capped.mean(axis=0)
    return capped / np.where(mu > 0, mu, 1.0)


def unit(x):
    """Standardized columns and unit mean squared row norm within this image."""
    z = x - x.mean(axis=0)
    sd = np.sqrt(np.mean(z * z, axis=0))
    np.divide(z, sd, where=sd > 1e-12, out=z)
    z[:, sd <= 1e-12] = 0.0
    return z / np.sqrt(max(1, (sd > 1e-12).sum()))


def operator(idx, d, width, center):
    w = np.exp(-0.5 * (d / width) ** 2)
    if not center:
        w[:, 0] = 0.0
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-15)
    n, k = d.shape
    return csr_matrix((w.ravel(), idx.ravel(), np.arange(n + 1) * k), shape=(n, n))


def design(xy, x, span):
    """All features are computed separately in each complete image or validation block."""
    if len(xy) != len(x) or len(x) < 2:
        raise ValueError("RNA and locations disagree")
    widths, count = SPANS[span]
    d, j = cKDTree(xy).query(xy, k=min(len(xy), count + 1), workers=1)
    if not (j[:, 0] == np.arange(len(x))).all() or (d[:, 1] <= 0).any():
        raise ValueError("Need unique spot locations")
    d = d / np.median(d[:, 1])
    u = scale(x)
    q = ranks(x)
    pools = (u, *(operator(j, d, width, True) @ u for width in widths))
    components = [b for a in pools for b in (ranks(a), np.log1p(a))]
    components.extend(operator(j, d, width, False) @ q for width in widths)
    return Design(unit(np.column_stack(components)), pools)


def extra(pools, family, c):
    """Compare each gene to another gene, or to fixed reference levels."""
    if family == "basic":
        return np.empty((len(pools[0]), 0))
    n = pools[0].shape[1]
    if family == "pair":
        i, j = np.triu_indices(n, k=1)
    elif family == "single_gene":
        i = np.repeat(np.arange(n), 11)
        levels = np.tile(np.exp2(np.arange(-5, 6)), n)
    else:
        raise ValueError("Unknown feature family")
    blocks = []
    for x in pools:
        a = x[:, i]
        b = x[:, j] if family == "pair" else levels
        blocks.append((a - b) / (a + b + c))
    return unit(np.column_stack(blocks))


def training_labels(y):
    """Two training scales of identical source target measurements."""
    q = ranks(y)
    return np.column_stack([q, ndtri(q + 0.5)])


def moments(xs, ys):
    """Sum within-field moments with equal field weights."""
    gram = np.zeros((xs[0].shape[1], xs[0].shape[1]))
    cov = np.zeros((xs[0].shape[1], ys[0].shape[1]))
    for x, y in zip(xs, ys, strict=True):
        if len(x) != len(y) or not np.isfinite(y).all():
            raise ValueError("One complete source label per spot is required")
        w = 1.0 / (len(xs) * len(x))
        gram += (x.T @ x) * w
        cov += (x.T @ y) * w
    return gram, cov


def path(stats, basic_width, tests, specs):
    """Ridge path with one eigendecomposition per relative block weight."""
    gram, cov = stats
    for weight in dict.fromkeys(s.weight for s in specs):
        selected = [s for s in specs if s.weight == weight]
        d = np.ones(len(gram))
        d[basic_width:] = np.sqrt(weight)
        values, vectors = np.linalg.eigh(gram * d[:, None] * d[None, :])
        basis = d[:, None] * vectors
        projection = basis.T @ cov
        projected = [x @ basis for x in tests]
        values = np.maximum(values, 0)
        for spec in selected:
            start = OUTCOMES.index(spec.target) * len(panel)
            coef = projection[:, start : start + len(panel)] / (
                values[:, None] + spec.penalty
            )
            yield spec, [p @ coef for p in projected]


def representations(maps, specs):
    """Cache one smoothing range, then stream one contrast block at a time."""
    for span in dict.fromkeys(s.span for s in specs):
        designs = [design(f.xy, f.x, span) for f in maps]
        for key in dict.fromkeys(s.geometry for s in specs if s.span == span):
            family, _, constant = key
            group = [s for s in specs if s.geometry == key]
            xs = [
                np.column_stack([d.basic, extra(d.pools, family, constant)])
                for d in designs
            ]
            yield group, designs[0].basic.shape[1], xs
            del xs


def validate(source, specs=SPECS):
    """Use entire images or the four original quadrants, separating them before smoothing."""
    blocks = base.inner_fields(source)
    labels = [training_labels(f.y) for f in blocks]
    results = {s: [] for s in specs}
    for group, width, xs in representations(blocks, specs):
        for i, x in enumerate(xs):
            stats = moments(xs[:i] + xs[i + 1 :], labels[:i] + labels[i + 1 :])
            for spec, (pred,) in path(stats, width, [x], group):
                rho = base.spearman(pred, labels[i][:, : len(panel)])
                results[spec].append(rho)
    return np.stack([np.mean(results[s], axis=0) for s in specs])


def select(scores, specs=SPECS):
    """Choose distinct configurations, keeping a single penalty per configuration."""
    if scores.shape != (len(specs), len(panel)) or not np.isfinite(scores).all():
        raise ValueError("Need a full source validation grid")
    common = np.median(scores, axis=1)
    choices = {}
    for method in METHODS:
        family = "pair" if method == "shared" else method
        for col, marker in enumerate(panel):
            metric = common if method == "shared" else (common + scores[:, col]) / 2
            unique = set()
            top = []
            for i in np.argsort(-metric, kind="stable"):
                s = specs[i]
                if s.family != family or s.config in unique:
                    continue
                unique.add(s.config)
                top.append(s)
                if len(top) == 5:
                    break
            if not top:
                raise ValueError("Missing candidate group")
            choices[method, marker] = top
    return choices


def fit_selected(source, queries, choices):
    """Refit once per shared configuration, aggregating votes in exact double-rank units."""
    needed = {}
    for (method, marker), group in choices.items():
        for s in group:
            needed.setdefault(s, []).append((method, panel.index(marker)))
    votes = [{m: np.zeros((len(q.x), len(panel))) for m in METHODS} for q in queries]
    labels = [training_labels(f.y) for f in source]
    n = len(source)
    for group, width, xs in representations([*source, *queries], list(needed)):
        stats = moments(xs[:n], labels)
        for s, estimates in path(stats, width, xs[n:], group):
            for table, yhat in zip(votes, estimates, strict=True):
                ordered = 2 * rankdata(yhat, axis=0)
                for method, j in needed[s]:
                    table[method][:, j] += ordered[:, j]
    return votes


def original(source, queries):
    """Recompute all source selections for the published 0.70607289 comparator."""
    selected = base.plans(base.tune(source))["molecular_ensemble"]
    train = base.encode(source)
    observed = [base.features(q.xy, q.x) for q in queries]
    estimates = [base.predict(train, observed, s) for s in selected]
    return [
        np.mean([ranks(x) for x in group], axis=0)
        for group in zip(*estimates, strict=True)
    ]


def predict(source, queries):
    """Require a single training donor and RNA-only query maps."""
    if len({f.donor for f in source}) != 1 or not all(
        type(q) is Query for q in queries
    ):
        raise ValueError("Use one training donor and unlabeled query maps")
    if {f.name for f in source} & {q.name for q in queries}:
        raise ValueError("Overlapping source and test maps")
    if not all(f.x.shape == (len(f.xy), len(genes)) for f in [*source, *queries]):
        raise ValueError("Expected the original RNA panel")
    scores = validate(source)
    choices = select(scores)
    estimates = fit_selected(source, queries, choices)
    for pred, old in zip(estimates, original(source, queries), strict=True):
        pred["original"] = old
        # The factor of four is shared by every spot. Scores use ranks only.
        pred["blend"] = 2 * rankdata(old, axis=0) + 2 * rankdata(pred["pair"], axis=0)
    return scores, choices, estimates


def grid_tables(held, scores, choices):
    rows = []
    for i, s in enumerate(SPECS):
        rows.append(
            {
                "held": held,
                "candidate": i,
                **vars(s),
                "median": np.median(scores[i]),
                **dict(zip(panel, scores[i], strict=True)),
            }
        )
    grid = pd.DataFrame(rows)
    chosen = []
    for (method, marker), group in choices.items():
        for pos, s in enumerate(group, 1):
            row = rows[SPECS.index(s)]
            total = row["median"]
            selected = total if method == "shared" else (total + row[marker]) / 2
            chosen.append(
                {
                    "held": held,
                    "method": method,
                    "marker": marker,
                    "position": pos,
                    "candidate": row["candidate"],
                    **vars(s),
                    "source_score": selected,
                }
            )
    return grid, pd.DataFrame(chosen)


def fingerprint(pred):
    """Hash the predicted ordering including ties, without any test labels."""
    if not np.isfinite(pred).all():
        raise ValueError("Invalid forecast")
    order = (rankdata(pred, axis=0) * 2).astype("<i8")
    return hashlib.sha256(order.tobytes()).hexdigest()


def summarize(fields):
    by = fields.groupby(["held", "method", "marker"])[["rho", "within_tile"]].mean()
    targets = by.groupby(["method", "marker"]).mean()
    medians = by.groupby(["held", "method"]).median()
    rows = []
    for method in targets.index.get_level_values("method").unique():
        group = targets.loc[method]
        rows.append(
            {
                "method": method,
                "overall": group.rho.median(),
                "average": group.rho.mean(),
                "A+B": medians.loc[("A+B", method), "rho"],
                "D": medians.loc[("D", method), "rho"],
                "within_tile": group.within_tile.median(),
                "marker_wins": int((group.rho > targets.loc["original", "rho"]).sum()),
            }
        )
    summary = pd.DataFrame(rows).set_index("method")
    if any(abs(summary.loc["original", k] - v) > 5.01e-9 for k, v in REFERENCE.items()):
        raise ValueError("The original ensemble failed its reproduction check")
    contrasts = []
    cols = list(REFERENCE)
    for control in ("original", "basic", "single_gene"):
        diff = summary.loc["pair", cols] - summary.loc[control, cols]
        passed = (
            summary.loc["pair", "overall"] >= THRESHOLD
            if control == "original"
            else diff["overall"] >= 0.005
        )
        contrasts.append(
            {
                "against": control,
                **diff.to_dict(),
                "passed": bool(passed and diff["A+B"] > 0 and diff["D"] > 0),
            }
        )
    return {
        "fields": fields,
        "donors": by.reset_index(),
        "targets": targets.reset_index(),
        "medians": medians.reset_index(),
        "summary": summary.reset_index(),
        "decisions": pd.DataFrame(contrasts),
    }


def evaluate(fields, predictions):
    records = []
    for f in fields:
        groups = tile.tiles(f.xy)
        for method, pred in predictions[f.name].items():
            for j, marker in enumerate(panel):
                records.append(
                    {
                        "held": f.donor,
                        "field": f.name,
                        "method": method,
                        "marker": marker,
                        "rho": tile.score(pred[:, j], f.y[:, j], None),
                        "within_tile": tile.score(pred[:, j], f.y[:, j], groups),
                    }
                )
    return summarize(pd.DataFrame(records))


def forecast(fields, held):
    source = [f for f in fields if f.donor != held]
    queries = [Query(f.name, f.xy, f.x) for f in fields if f.donor == held]
    scores, selection, estimates = predict(source, queries)
    grid, chosen = grid_tables(held, scores, selection)
    return grid, chosen, {q.name: p for q, p in zip(queries, estimates, strict=True)}


def run(fields):
    grids = []
    selections = []
    hashes = []
    predictions = {}
    for held in ("D", "A+B"):
        grid, chosen, result = forecast(fields, held)
        grids.append(grid)
        selections.append(chosen)
        predictions.update(result)
        for field, table in result.items():
            for method, pred in table.items():
                hashes.append(
                    {
                        "held": held,
                        "field": field,
                        "method": method,
                        "spots": len(pred),
                        "sha256": fingerprint(pred),
                    }
                )
        print(f"Finished forecasts for {held}", flush=True)
    # Both sets of predictions must exist before scoring any test image.
    return {
        "grid": pd.concat(grids, ignore_index=True),
        "choices": pd.concat(selections, ignore_index=True),
        "predictions": pd.DataFrame(hashes),
        **evaluate(fields, predictions),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/night/balance"))
    args = p.parse_args()
    results = run(load(args.data))
    args.out.mkdir(parents=True, exist_ok=True)
    for key, table in results.items():
        table.to_csv(args.out / f"{key}.csv", index=False, float_format="%.8f")
    print(results["summary"].to_string(index=False))
    print(results["decisions"].to_string(index=False))


if __name__ == "__main__":
    main()
