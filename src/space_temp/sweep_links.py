"""Nested, study-specific model search for the two paired tonsil assays."""

import argparse
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .download import manifest, verify_dataset
from .links import ions, rna
from .transfer import panel, ranks

PENALTIES = (0.0001, 0.001, 0.005, 0.02, 0.1, 0.5)
ENSEMBLE_SIZE = 5


@dataclass
class Field:
    name: str
    donor: str
    xy: np.ndarray
    x: np.ndarray
    y: np.ndarray


def studies(data):
    """Use exactly the rows, predictors and targets of space_temp.links."""
    verify_dataset(data)
    fields = []
    targets = []
    for key in sorted(manifest()):
        if key.endswith(".fcs"):
            (xy, x, y), names = ions(data / key)
            if fields and names != targets:
                raise ValueError("Ion labels do not agree across fields")
            targets = names
            fields.append(Field(Path(key).stem, key[5], xy, x, y))
    yield "protein_to_mass", fields, targets
    with tarfile.open(data / "stonsil.tar") as z:
        fields = [
            Field(key, "D" if key == "D1" else "A+B", *rna(z, key))
            for key in ("A1", "B1", "D1")
        ]
    yield "rna_to_protein", fields, panel


def inner_fields(train):
    """Leave out complete fields or partition the only available training image."""
    if len(train) > 1:
        return train
    field = train[0]
    right, bottom = (field.xy > np.median(field.xy, axis=0)).T
    labels = 2 * right.astype(int) + bottom
    chunks = []
    for i in range(4):
        keep = labels == i
        if keep.sum() < 5:
            raise ValueError("Too few points for blocked inner validation")
        chunks.append(
            Field(
                f"{field.name}/{i}",
                field.donor,
                field.xy[keep],
                field.x[keep],
                field.y[keep],
            )
        )
    return chunks


def standardize(x):
    """Keep an input column's scale comparable to a uniform rank feature."""
    return (x - x.mean(axis=0)) / np.maximum(x.std(axis=0), 1e-9) / np.sqrt(12)


def features(xy, raw):
    """Build within-field predictors from observed signals and locations only."""
    x = raw.astype(float)
    q = ranks(x)
    dist, idx = cKDTree(xy).query(xy, k=min(60, len(xy)))
    dist /= np.median(dist[:, 1])

    def smooth(z, width):
        w = np.exp(-0.5 * (dist / width) ** 2)
        w[:, 0] = 0
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        return np.einsum("nk,nkp->np", w, z[idx])

    # Match the original baseline including the tree query size for ties.
    four = cKDTree(xy).query(xy, k=5)[1][:, 1:]
    baseline = np.hstack((q, q[four].mean(axis=1)))
    pos = np.hstack((standardize(xy), standardize((xy - xy.mean(axis=0)) ** 2)))
    out = {
        "spatial/four": baseline,
        "coord/only": pos,
        "coord/four": np.hstack((baseline, pos)),
    }
    for transform, z in [
        ("rank", q),
        ("scaled", standardize(x)),
        ("log", standardize(np.log1p(x / np.maximum(x.mean(axis=0), 1e-9)))),
    ]:
        a, b, c = [smooth(z, width) for width in (0.69, 1.45, 2.75)]
        out["local/" + transform] = z
        out["coord/" + transform] = np.hstack((z, a, b, c, pos))
        groups = {
            "medium": [b],
            "two": [a, c],
            "three": [a, b, c],
            "standard": [standardize(f) for f in (a, b, c)],
            "ranks": [ranks(f) for f in (a, b, c)],
            "variance": [a, b, c, standardize(smooth(z * z, 1.45) - b * b)],
            "square": [a, b, c, standardize(z * z)],
            "interact": [a, b, c, 2 * z * b, 2 * a * c],
        }
        if transform != "rank":
            groups["mixed"] = [a, b, c, q, smooth(q, 1.45)]
        for suffix, columns in groups.items():
            out[f"spatial/{transform}_{suffix}"] = np.hstack([z, *columns])
    return out


def encode(fields):
    return [(features(f.xy, f.x), ranks(f.y)) for f in fields]


def predict(train, test_features, spec):
    """Fit a multi-output ridge model, weighting each training field equally."""
    key, penalty = spec
    blocks = [xs[key] for xs, _ in train]
    y = np.vstack([targets for _, targets in train])
    w = np.hstack([np.full(len(b), 1 / (len(b) * len(train))) for b in blocks])
    x = np.vstack(blocks)
    center = w @ x
    x -= center
    gram = x.T @ (w[:, None] * x)
    coef = np.linalg.solve(gram + penalty * np.eye(len(gram)), x.T @ (w[:, None] * y))
    return [(xs[key] - center) @ coef for xs in test_features]


def project(values, coords):
    """Remove the intercept and four within-field position terms columnwise."""
    centered = values - values.mean(axis=0)
    return centered - coords @ np.linalg.lstsq(coords, centered, rcond=None)[0]


def geometry_adjusted(train, observed, specs):
    """Fit coordinate trends and predict the remaining variation separately."""
    key = "coord/only"
    trend = predict(train, observed, (key, 0.005))

    def remove_trends(xs):
        return {k: project(xs[k], xs[key]) for k, _ in specs}

    residual_train = [(remove_trends(xs), project(ys, xs[key])) for xs, ys in train]
    residual_xs = [remove_trends(xs) for xs in observed]
    # Average the raw predictions in rank units, so they can be added to a trend.
    estimates = [predict(residual_train, residual_xs, spec) for spec in specs]
    return [
        (t, np.mean([e[i] for e in estimates], axis=0)) for i, t in enumerate(trend)
    ]


def spearman(pred, truth_ranks, coords=None):
    p = ranks(pred)
    if coords is not None:
        # Test outcomes enter here only as part of the partial correlation metric.
        p = project(p, coords)
        truth_ranks = project(truth_ranks, coords)
    den = np.linalg.norm(p, axis=0) * np.linalg.norm(truth_ranks, axis=0)
    if np.any(den == 0):
        raise ValueError("Constant prediction or target would change scored panel")
    return np.sum(p * truth_ranks, axis=0) / den


def tune(train):
    """Rank candidates on inner folds only. A single ranking covers all targets."""
    blocks = encode(inner_fields(train))
    scores = {}
    for name in blocks[0][0]:
        for penalty in PENALTIES:
            spec = name, penalty
            vals = []
            for i, (xs, ys) in enumerate(blocks):
                pred = predict(blocks[:i] + blocks[i + 1 :], [xs], spec)[0]
                vals.append(spearman(pred, ys))
            scores[spec] = np.median(np.mean(vals, axis=0))
    return sorted(scores.items(), key=lambda s: -s[1])


def plans(ranked):
    """Predefined reports. Coordinate shortcuts cannot enter molecular selection."""

    def pick(group, n):
        return [spec for spec, _ in ranked if spec[0].startswith(group)][:n]

    return {
        "original_local": [("local/rank", 0.005)],
        "original_spatial": [("spatial/four", 0.005)],
        "tuned_local": pick("local/", ENSEMBLE_SIZE),
        "tuned_spatial": pick("spatial/", ENSEMBLE_SIZE),
        "single_best_inner": pick(("local/", "spatial/"), 1),
        "molecular_ensemble": pick(("local/", "spatial/"), ENSEMBLE_SIZE),
        "coordinates_only": [("coord/only", 0.005)],
        "coordinate_probe": pick("coord/", ENSEMBLE_SIZE),
    }


def run(task, fields, targets):
    rows, selections = [], []
    for donor in sorted({f.donor for f in fields}):
        train = [f for f in fields if f.donor != donor]
        test = [f for f in fields if f.donor == donor]
        ranked = tune(train)
        policies = plans(ranked)
        print(task, donor, len(ranked), "candidates per fold")
        fit = encode(train)
        observed = [features(f.xy, f.x) for f in test]
        estimates = {}
        for policy, specs in policies.items():
            for i, spec in enumerate(specs, 1):
                if spec not in estimates:
                    estimates[spec] = [ranks(p) for p in predict(fit, observed, spec)]
                selections.append((task, donor, policy, i, *spec, dict(ranked)[spec]))
            for j, field in enumerate(test):
                pred = np.mean([estimates[s][j] for s in specs], axis=0)
                rho = spearman(pred, ranks(field.y))
                rows.extend(
                    (task, donor, field.name, policy, t, r)
                    for t, r in zip(targets, rho, strict=True)
                )
        # Post hoc check, isolated from the inner model selection.
        adjusted = geometry_adjusted(fit, observed, policies["molecular_ensemble"])
        for j, field in enumerate(test):
            trend, residual = adjusted[j]
            truth = ranks(field.y)
            for policy, rho in [
                ("coordinates_plus_residual", spearman(trend + residual, truth)),
                ("partial_rho", spearman(residual, truth, observed[j]["coord/only"])),
            ]:
                rows.extend(
                    (task, donor, field.name, policy, t, r)
                    for t, r in zip(targets, rho, strict=True)
                )
    return rows, selections


def summarize(frame):
    """Match original score: images within donors, donors within targets, then median."""
    grouped = frame.groupby(["task", "policy", "held_out", "target"]).rho.mean()
    by_donor = grouped.groupby(["task", "policy", "held_out"]).median().unstack()
    avg = grouped.groupby(["task", "policy", "target"]).mean()
    score = avg.groupby(["task", "policy"]).median()
    return score, by_donor, avg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs/search/links"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, selections = [], []
    for task, fields, names in studies(args.data):
        r, s = run(task, fields, names)
        rows.extend(r)
        selections.extend(s)
    frame = pd.DataFrame(
        rows, columns=["task", "held_out", "image", "policy", "target", "rho"]
    )
    diag = frame.policy.isin(["coordinates_plus_residual", "partial_rho"])
    score, by_donor, avg = summarize(frame.loc[~diag])
    checks, detail, _ = summarize(frame.loc[diag])
    print(checks.unstack("task").round(5))
    checks.to_csv(args.out / "diagnostics.csv", float_format="%.8f")
    detail.stack().rename("median_rho").to_csv(
        args.out / "diagnostics_donors.csv", float_format="%.8f"
    )
    print(score.unstack("task").round(5))
    chosen = pd.DataFrame(
        selections,
        columns=[
            "task",
            "held_out",
            "policy",
            "position",
            "features",
            "penalty",
            "inner_rho",
        ],
    )
    chosen.to_csv(args.out / "selections.csv", index=False, float_format="%.8f")
    score.to_csv(args.out / "summary.csv", float_format="%.8f")
    by_donor.stack().rename("median_rho").to_csv(
        args.out / "donors.csv", float_format="%.8f"
    )
    avg.unstack("policy").to_csv(args.out / "targets.csv", float_format="%.8f")


if __name__ == "__main__":
    main()
