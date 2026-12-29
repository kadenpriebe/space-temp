"""Select rank ensembles by reciprocal validation on two source labs."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .download import verify_dataset
from .sweep_transfer import (
    CONTEXTS,
    LABS,
    PENALTIES,
    TRANSFORMS,
    correlation,
    external_fields,
    features,
    field_weights,
    fit,
    fractions,
    markers,
    neighbors,
    ranks,
    source_fields,
)

CANDIDATES = list(product(TRANSFORMS, [k for k in CONTEXTS if k != "local"], PENALTIES))
GRID = list(product((0.0, 0.25, 0.5, 0.75, 1.0), (2, 4, 8, 16, 32)))


def members(scores, a, k):
    """scores has one row per marker, one column per model. No external scores."""
    pooled = a * scores + (1 - a) * scores.mean(axis=0, keepdims=True)
    return np.argsort(-pooled, axis=1, kind="stable")[:, :k]


def designs(fields, nn, j, matched, method):
    return [
        features(fractions(f.inputs[j]) if matched else f.inputs[j], idx, method)
        for f, idx in zip(fields, nn)
    ]


def source_predictions(fields, nn, j, matched):
    """Each column is a within-field rank from training on the opposite lab."""
    pred = [np.empty((len(f.xy), len(CANDIDATES))) for f in fields]
    for method in TRANSFORMS:
        ds = designs(fields, nn, j, matched, method)
        for context, lab in product(CONTEXTS, LABS):
            if context == "local":
                continue
            train = [i for i, f in enumerate(fields) if f.lab != lab]
            beta = fit(
                [ds[i][context] for i in train],
                [fields[i].targets[j] for i in train],
                [fields[i] for i in train],
                PENALTIES,
            )
            cols = [CANDIDATES.index((method, context, p)) for p in PENALTIES]
            for i, f in enumerate(fields):
                if f.lab == lab:
                    pred[i][:, cols] = ranks(ds[i][context] @ beta)
    return pred


def select(fields, matched):
    if {f.lab for f in fields} != set(LABS):
        raise ValueError("Only source labs can enter ensemble selection")
    nn = [neighbors(f.xy) for f in fields]
    weights = field_weights(fields)
    pred = [source_predictions(fields, nn, j, matched) for j in range(len(markers))]
    base = np.stack(
        [
            weights
            @ np.stack([correlation(p, f.targets[j]) for p, f in zip(ps, fields)])
            for j, ps in enumerate(pred)
        ]
    )
    all_members = [members(base, a, k) for a, k in GRID]
    perf = []
    for j, ps in enumerate(pred):
        scores = []
        for p, field in zip(ps, fields):
            avg = np.column_stack([p[:, m[j]].mean(axis=1) for m in all_members])
            scores.append(correlation(avg, field.targets[j]))
        perf.append(weights @ np.stack(scores))
    values = np.mean(perf, axis=0)
    search = pd.DataFrame(GRID, columns=["marker_weight", "k"])
    search["source_mean"] = values
    return search, all_members[np.argmax(values)]


def evaluate(fields, tests, matched, selected):
    """Test features already match the conditions used in the initial search."""
    source_nn = [neighbors(f.xy) for f in fields]
    test_nn = [neighbors(f.xy) for f in tests]
    out = []
    for j, target in enumerate(markers):
        predictions = [[] for f in tests]
        for method in sorted({CANDIDATES[i][0] for i in selected[j]}):
            train = designs(fields, source_nn, j, matched, method)
            valid = designs(tests, test_nn, j, False, method)
            for i in selected[j]:
                transform, ctx, penalty = CANDIDATES[i]
                if transform != method:
                    continue
                beta = fit(
                    [d[ctx] for d in train],
                    [f.targets[j] for f in fields],
                    fields,
                    [penalty],
                )
                for ps, z in zip(predictions, valid):
                    ps.append(ranks(z[ctx] @ beta))
        for f, ps in zip(tests, predictions):
            out.append(
                (target, f.name, correlation(np.mean(ps, axis=0), f.targets[j])[0])
            )
    return pd.DataFrame(out, columns=["marker", "section", "rho"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/search/ensemble"))
    args = p.parse_args()
    verify_dataset(args.data)
    args.out.mkdir(exist_ok=True, parents=True)
    fields = source_fields(args.data)
    choices = {}
    rows = []
    grids = []
    for key, matched in (("supplied", False), ("visible_both", True)):
        grid, picked = select(fields, matched)
        choices[key] = (matched, picked)
        grids.append(grid.assign(inputs=key))
        for name, models in zip(markers, picked):
            rows.extend((key, name, *CANDIDATES[idx]) for idx in models)
        print(key, grid.loc[grid.source_mean.idxmax()].to_dict(), flush=True)
    pd.concat(grids).to_csv(args.out / "search.csv", index=False, float_format="%.8f")
    pd.DataFrame(
        rows, columns=["inputs", "marker", "transform", "context", "penalty"]
    ).to_csv(args.out / "choices.csv", index=False)
    report = []
    for key, (matched, picked) in choices.items():
        tests = list(external_fields(args.data, matched))
        scores = evaluate(fields, tests, matched, picked)
        report.append(scores.assign(inputs=key))
        print(key, scores.rho.mean(), flush=True)
    pd.concat(report).to_csv(
        args.out / "sections.csv", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    main()
