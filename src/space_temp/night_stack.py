"""Estimate how much to trust different protein maps at broad and fine scales."""

import argparse
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from . import night_align as graph
from . import night_balance as pair
from . import night_rna as kernels
from . import sweep_links as base
from .links import genes
from .transfer import panel, ranks

EXPERTS = ("original", "prior_pair", "local", "adaptive", "regional")
PENALTIES = (0.003, 0.03, 0.3)
REFERENCE = np.eye(len(EXPERTS))[0]
PRIMARY = "combined"
CHECKS = {
    "original": pair.REFERENCE,
    "prior_pair": graph.PREVIOUS,
    "local": {"overall": 0.63138164},
    "adaptive": {"overall": 0.70386974},
    "regional": {"overall": 0.69879436},
}


@dataclass(frozen=True)
class RNA:
    """The kernel model sees pre-normalized proportions and no count data."""

    xy: np.ndarray
    x: np.ndarray
    y: np.ndarray | None = None

    def rna(self, cols):
        return self.x[:, cols]


def kernel_maps(train, queries):
    blocks = base.inner_fields(train)
    grid = {}
    cols = np.arange(len(genes))
    modes = ("local", "adaptive")
    specs = {
        (design, scale, penalty)
        for design in ("local", "adaptive_rank", "adaptive_log")
        for scale in kernels.SCALES
        for penalty in kernels.PENALTIES
    }
    for i, held in enumerate(blocks):
        source = [RNA(f.xy, f.x, f.y) for j, f in enumerate(blocks) if j != i]
        q = RNA(held.xy, held.x)
        target = ranks(held.y)
        for spec, (pred,) in kernels.predict(source, [q], "rna22", cols, specs):
            grid.setdefault(spec, []).append(base.spearman(pred, target))
    rules = kernels.rules({k: np.median(np.mean(v, axis=0)) for k, v in grid.items()})
    use = {s for mode in modes for s in rules[mode]}
    source = [RNA(f.xy, f.x, f.y) for f in train]
    test = [RNA(q.xy, q.x) for q in queries]
    fitted = {
        s: [ranks(p) for p in pred]
        for s, pred in kernels.predict(source, test, "rna22", cols, use)
    }
    return {
        mode: [
            np.mean([fitted[s][i] for s in rules[mode]], axis=0)
            for i in range(len(test))
        ]
        for mode in modes
    }


def regional(train, queries, cache):
    """Earlier multi-band estimator with covariance adjustment fixed at zero."""
    specs = tuple(s for s in graph.SPECS if s.family == "unadjusted")
    grid = np.median(graph.validate(train, cache, specs), axis=2)
    best = grid.argmax(axis=1)
    order = sorted(range(len(specs)), key=lambda k: -grid[k, best[k]])
    picks = [(i, best[i]) for i in order[:5]]
    source = [graph.inputs(f.xy, f.x, cache) for f in train]
    test = [graph.inputs(q.xy, q.x, cache) for q in queries]
    y = [m.modes.T @ ranks(f.y) for m, f in zip(source, train, strict=True)]
    return graph.ensemble(source, test, y, picks, specs=specs)


def observed(field):
    return pair.Query(field.name, field.xy, field.x)


def forecasts(train, queries, cache):
    """Nested base fitting. Queries carry RNA and positions only."""
    if not train or len({f.donor for f in train}) != 1 or not queries:
        raise ValueError("Expected one training donor and at least one query")
    if not all(isinstance(q, pair.Query) for q in queries):
        raise ValueError("Expected unlabeled RNA queries")
    if {q.name for q in queries} & {f.name for f in train}:
        raise ValueError("Source overlaps a query")
    models = graph.prior(train, queries)
    models.update(kernel_maps(train, queries))
    models["regional"] = regional(train, queries, cache)
    return [
        np.stack([ranks(models[k][i]) for k in EXPERTS], axis=-1)
        for i in range(len(queries))
    ]


def cross_fit(source, cache):
    blocks = base.inner_fields(source)
    out = []
    audit = []
    details = []
    for i, held in enumerate(blocks):
        train = blocks[:i] + blocks[i + 1 :]
        (forecast,) = forecasts(train, [observed(held)], cache)
        target = ranks(held.y)
        out.append((graph.geometry(held.xy, cache).modes, forecast, target))
        for j, key in enumerate(EXPERTS):
            x = forecast[:, :, j]
            audit.append(
                {
                    "source": held.donor,
                    "validation": held.name,
                    "fit_blocks": "+".join(f.name for f in train),
                    "model": key,
                    "spots": len(x),
                    "sha256": pair.fingerprint(x),
                    **dict(zip(panel, base.spearman(x, target), strict=True)),
                }
            )
        by_expert = {key: forecast[:, :, j] for j, key in enumerate(EXPERTS)}
        rows, _ = graph.diagnose(held, by_expert, cache)
        details.extend(rows)
        print("Training predictions ready for", held.name, flush=True)
    return out, audit, details


def partition(modes, x, divisor, seed=None):
    """Orthogonal separation in spot coordinates. Extra dimensions stay separate."""
    if divisor is None:
        return (x,)
    k = modes.shape[1] // divisor
    if not 0 < k < modes.shape[1]:
        raise ValueError("Too few spots for this scale")
    q = (
        modes[:, :k]
        if seed is None
        else modes[:, np.random.default_rng(seed).permutation(modes.shape[1])[:k]]
    )
    broad = graph.projection(q, x.reshape(len(x), -1)).reshape(x.shape)
    return broad, x - broad


def coefficient(x, y):
    """Average three nonnegative ridge fits anchored at the original predictor."""
    eye = np.eye(len(EXPERTS))
    return np.mean(
        [
            nnls(np.vstack([x, eye * np.sqrt(p)]), np.r_[y, REFERENCE * np.sqrt(p)])[0]
            for p in PENALTIES
        ],
        axis=0,
    )


def fit_component(blocks):
    """Each source block and marker has equal weight irrespective of its power."""
    features, response = [], []
    for x, y in blocks:
        norm = np.linalg.norm(y, axis=0) * np.sqrt(len(blocks))
        if not np.isfinite(norm).all() or np.any(norm <= 1e-12):
            raise ValueError("Constant or missing training component")
        features.append(x / norm[None, :, None])
        response.append(y / norm)
    X = np.concatenate(features)
    Y = np.concatenate(response)
    separate = np.stack([coefficient(X[:, j, :], Y[:, j]) for j in range(len(panel))])
    root = np.sqrt(len(panel))
    shared = coefficient(X.reshape(-1, len(EXPERTS)) / root, Y.ravel() / root)
    return separate, np.broadcast_to(shared, separate.shape)


def calibrate(blocks, divisor, seed=None):
    groups = []
    for q, x, y in blocks:
        groups.append(
            list(
                zip(
                    partition(q, x, divisor, seed),
                    partition(q, y, divisor, seed),
                    strict=True,
                )
            )
        )
    bands = [fit_component(b) for b in zip(*groups, strict=True)]
    return np.stack([p[0] for p in bands]), np.stack([p[1] for p in bands])


def fit_rules(blocks):
    separate, shared = calibrate(blocks, 32)
    combined = (separate + shared) / 2
    broad = combined.copy()
    broad[0] = REFERENCE
    detail = combined.copy()
    detail[1] = REFERENCE
    rules = {
        PRIMARY: (32, None, combined),
        "individual": (32, None, separate),
        "shared": (32, None, shared),
        "original_broad": (32, None, broad),
        "original_detail": (32, None, detail),
    }
    for d, seed, key in [
        (None, None, "one_scale"),
        (64, None, "cut64"),
        (16, None, "cut16"),
        *((32, s, f"shuffled_{s}") for s in graph.SEEDS),
    ]:
        rules[key] = (d, seed, np.mean(calibrate(blocks, d, seed), axis=0))
    return rules


def apply(rules, modes, x):
    out = {key: x[:, :, j] for j, key in enumerate(EXPERTS)}
    # Twice the centered ranks are integers, including for ties.
    out["average"] = np.rint(2 * len(x) * x).sum(axis=2)
    for key, (divisor, seed, coef) in rules.items():
        sections = partition(modes, x, divisor, seed)
        out[key] = sum(
            (signal * weights).sum(axis=2)
            for signal, weights in zip(sections, coef, strict=True)
        )
    return out


def forecast(fields, held, cache):
    source = [f for f in fields if f.donor != held]
    queries = [observed(f) for f in fields if f.donor == held]
    if (
        not queries
        or len({f.donor for f in source}) != 1
        or len({f.name for f in fields}) != len(fields)
    ):
        raise ValueError("Need disjoint fields with one training donor")
    blocks, records, training_scores = cross_fit(source, cache)
    rules = fit_rules(blocks)
    weights = []
    for key, (divisor, _, coef) in rules.items():
        for k, row in enumerate(coef):
            for marker, values in zip(panel, row, strict=True):
                weights.append(
                    {
                        "held": held,
                        "rule": key,
                        "component": "all"
                        if divisor is None
                        else ["broad", "detail"][k],
                        "marker": marker,
                        **dict(zip(EXPERTS, values, strict=True)),
                    }
                )
    inputs = forecasts(source, queries, cache)
    predictions = {
        q.name: apply(rules, graph.geometry(q.xy, cache).modes, x)
        for q, x in zip(queries, inputs, strict=True)
    }
    return predictions, records, weights, training_scores


def check(summary):
    for method, reference in CHECKS.items():
        for column, value in reference.items():
            observed = summary.loc[method, column]
            if not np.isfinite(observed) or abs(observed - value) > 5.01e-9:
                raise ValueError(
                    f"{method} comparator changed on {column}: {observed:.10f}"
                )


def decisions(summary):
    """Apply all four fixed comparisons to the primary combination only."""
    rows = []
    for name, control in (
        ("performance", "original"),
        ("scale", "one_scale"),
        ("scale", "shuffled"),
        ("detail", "original"),
    ):
        gain = summary.loc[PRIMARY] - summary.loc[control]
        if name == "performance":
            passed = (
                summary.loc[PRIMARY, "overall"] >= pair.THRESHOLD
                and gain["A+B"] > 0
                and gain["D"] > 0
            )
        elif name == "scale":
            passed = gain.overall >= 0.005 and gain["A+B"] > 0 and gain["D"] > 0
        else:
            passed = (
                gain.detail >= 0.010
                and gain["detail_A+B"] > 0
                and gain["detail_D"] > 0
                and gain.smooth >= -0.005
            )
        rows.append(
            dict(test=name, against=control, **gain.to_dict(), passed=bool(passed))
        )
    return pd.DataFrame(rows)


def summarize(rows):
    fields = pd.DataFrame(rows)
    cols = ["rho", "within_tile", "smooth", "detail", "random_detail"]
    keys = ["held", "field", "method", "marker"]
    if not np.isfinite(fields[cols]).all().all():
        raise ValueError("Missing scores")
    by_image = fields.groupby(keys)[cols].mean()
    by_donor = by_image.groupby(["held", "method", "marker"]).mean()
    targets = by_donor.groupby(["method", "marker"]).mean()
    medians = by_donor.groupby(["held", "method"]).median()
    summary = targets.groupby("method").median().rename(columns={"rho": "overall"})
    summary["average"] = targets.rho.groupby("method").mean()
    for donor in ("A+B", "D"):
        summary[donor] = medians.loc[donor, "rho"]
        summary[f"detail_{donor}"] = medians.loc[donor, "detail"]
    check(summary)
    terms, marker_terms = graph.contributions(fields)
    return {
        "fields": fields,
        "donors": by_donor.reset_index(),
        "targets": targets.reset_index(),
        "medians": medians.reset_index(),
        "summary": summary.reset_index(),
        "decisions": decisions(summary),
        "terms": terms.reset_index(),
        "marker_terms": marker_terms.reset_index(),
    }


def run(fields, cache):
    predictions = {}
    records, weights, training, hashes = [], [], [], []
    for held in ("D", "A+B"):
        by_image, audit, coefs, train_scores = forecast(fields, held, cache)
        records.extend(audit)
        weights.extend(coefs)
        training.extend(train_scores)
        predictions.update(by_image)
        for name, table in by_image.items():
            for method, pred in table.items():
                hashes.append(
                    {
                        "held": held,
                        "field": name,
                        "model": method,
                        "spots": len(pred),
                        "sha256": pair.fingerprint(pred),
                    }
                )
        print(f"{held}: forecast ranks finalized", flush=True)
    rows = []
    for f in fields:
        values, _ = graph.diagnose(f, predictions[f.name], cache)
        rows.extend(values)
    return {
        "validation": pd.DataFrame(records),
        "validation_scores": pd.DataFrame(training).rename(
            columns={"held": "source", "field": "validation"}
        ),
        "weights": pd.DataFrame(weights),
        "predictions": pd.DataFrame(hashes),
        **summarize(rows),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/night/stack"))
    args = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="night-stack-") as tmp:
        results = run(pair.load(args.data), Path(tmp))
    args.out.mkdir(parents=True, exist_ok=True)
    for key, table in results.items():
        table.to_csv(args.out / f"{key}.csv", index=False, float_format="%.8f")
    print(results["summary"].to_string(index=False))
    print(results["decisions"].to_string(index=False))


if __name__ == "__main__":
    main()
