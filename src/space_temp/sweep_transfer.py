"""Source-only model selection for the seven-marker, cross-lab tonsil benchmark."""

import argparse
import tarfile
from collections import Counter
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import ndtri

from .download import manifest, verify_file
from .external import cols, markers, read, visible_fraction
from .transfer import fcs, prox, ranks

LABS = ("Tay", "Coskun")
PENALTIES = (0.0005, 0.005, 0.05, 0.5)
TRANSFORMS = ("rank", "gaussian", "whiten")
CONTEXTS = ("local", "near", "medium", "wide", "multi", "spread", "quadratic")
SECTIONS = (("GSM8195499", "A1"), ("GSM8195501", "D1"))


@dataclass
class Field:
    lab: str
    donor: str
    name: str
    xy: np.ndarray
    # Only six visible columns in each task. Targets are separate.
    inputs: list
    targets: list


def source_fields(root):
    fields = []
    with tarfile.open(root / "stonsil.tar") as archive:
        for name in ("A1", "B1", "D1"):
            xy, counts, inc = prox(archive, name)
            inc = inc[cols]
            tasks = [mask_pairs(counts, inc, j) for j in range(7)]
            fields.append(
                Field(
                    "Tay",
                    "D" if name == "D1" else "AB",
                    name,
                    xy,
                    [x for x, y in tasks],
                    [y for x, y in tasks],
                )
            )
    for path in sorted(root.glob("Donor?_*.fcs")):
        df = fcs(path)
        groups = df.groupby([df.X.floordiv(50), df.Y.floordiv(50)])
        means = groups[markers].mean().loc[groups.size() >= 5]
        values, xy = means.to_numpy(float), np.array(means.index.tolist())
        fields.append(
            Field(
                "Coskun",
                path.stem[5],
                path.stem,
                xy,
                [np.delete(values, j, 1) for j in range(7)],
                [ranks(values[:, j]) for j in range(7)],
            )
        )
    if len(fields) != 14:
        raise ValueError("Expected three Tay sections and eleven Coskun fields")
    return fields


def mask_pairs(counts, inc, j):
    """Exclude every pair involving j before estimating the other abundances."""
    keep = inc[j] == 0
    x = (np.delete(inc, j, axis=0)[:, keep] @ counts[keep]).T
    return x, ranks(inc[j] @ counts)


def external_fields(root, visible):
    for sid, section in SECTIONS:
        xy, values = read(root, sid, section)
        if visible:
            _, unlogged = read(root, sid, section, undo_transform=True)
            x = [visible_fraction(unlogged, j) for j in range(7)]
        else:
            x = [np.delete(values, j, 1) for j in range(7)]
        yield Field("SpatialGlue", "", sid, xy, x, [ranks(v) for v in values.T])


def fractions(x):
    mass = x.sum(axis=1, keepdims=True)
    return np.divide(x, mass, out=np.zeros(x.shape), where=mass > 0)


def transform(x, method):
    r = ranks(x)
    if method == "rank":
        return r
    if method == "gaussian":
        return ndtri(r + 0.5) / np.sqrt(12)
    if method == "whiten":
        # Fit on the visible map only. Use 20% shrinkage towards independent ranks.
        cov = (r.T @ r) * (12 / len(r))
        vals, vecs = np.linalg.eigh(cov)
        return ((r @ vecs) / np.sqrt(0.8 * vals + 0.2)) @ vecs.T
    raise ValueError(method)


def neighbors(xy):
    if len(xy) < 2:
        raise ValueError("Each field needs at least two positions")
    if len(np.unique(xy, axis=0)) != len(xy):
        raise ValueError("Spatial positions within a field must be unique")
    return cKDTree(xy).query(xy, k=min(37, len(xy)))[1][:, 1:]


def features(x, idx, method):
    """Image-local transforms, never using hidden channels or mixing fields."""
    r = transform(x, method)
    near = r[idx[:, :6]].mean(1)
    medium = r[idx[:, :18]].mean(1)
    wide = r[idx].mean(1)
    multi = np.column_stack((r, near, medium, wide))
    spread = r[idx[:, :18]].std(1)
    u, v = np.triu_indices(r.shape[1])
    interactions = r[:, u] * r[:, v] * np.sqrt(12)
    return {
        "local": r,
        "near": np.column_stack((r, near)),
        "medium": np.column_stack((r, medium)),
        "wide": np.column_stack((r, wide)),
        "multi": multi,
        "spread": np.column_stack((multi, spread)),
        "quadratic": np.column_stack((multi, interactions)),
    }


def field_weights(fields):
    labs = {f.lab for f in fields}
    counts = Counter((f.lab, f.donor) for f in fields)
    donors = Counter(lab for lab, donor in counts)
    return np.array(
        [1.0 / (len(labs) * donors[f.lab] * counts[f.lab, f.donor]) for f in fields]
    )


def fit(xs, ys, fields, penalties):
    """Weighted ridge. Balance labs, donors, fields and then positions."""
    w = np.concatenate(
        [np.full(len(x), a / len(x)) for a, x in zip(field_weights(fields), xs)]
    )
    x, y = np.vstack(xs), np.concatenate(ys)
    x -= w @ x
    gram = x.T @ (x * w[:, None])
    rhs = x.T @ (w * y)
    eye = np.eye(gram.shape[0])
    # Omit intercept because the metric depends only on within-image ranks.
    return np.column_stack([np.linalg.solve(gram + a * eye, rhs) for a in penalties])


def correlation(p, y):
    """One correlation per prediction column against a centered target rank."""
    r = ranks(p)
    return (r.T @ y) / np.maximum(np.linalg.norm(r, axis=0) * np.linalg.norm(y), 1e-14)


def select_grid(fields, use_fractions, stress=False):
    """Choose parameters on the two source labs, never on the external sections."""
    if {f.lab for f in fields} != set(LABS):
        raise ValueError("Source-only validation requires exactly Tay and Coskun")
    nn = [neighbors(f.xy) for f in fields]
    records = []
    for j, method in product(range(7), TRANSFORMS):
        designs = [
            features(
                fractions(f.inputs[j]) if use_fractions else f.inputs[j], idx, method
            )
            for f, idx in zip(fields, nn)
        ]
        if stress:
            # Stress-test measurement noise in source validation only.
            # Same normal draws across transforms, and only six visible inputs.
            noisy = []
            for i, (f, idx) in enumerate(zip(fields, nn)):
                rng = np.random.default_rng(11 + i + 17 * j)
                x = fractions(f.inputs[j]) if use_fractions else f.inputs[j]
                z = ndtri(ranks(x) + 0.5) + 0.6 * rng.normal(size=x.shape)
                noisy.append(features(z, idx, method))
        valid = noisy if stress else designs
        for context, held in product(CONTEXTS, LABS):
            training = [f for f in fields if f.lab != held]
            test = [f for f in fields if f.lab == held]
            xs = [d[context] for f, d in zip(fields, designs) if f.lab != held]
            beta = fit(xs, [f.targets[j] for f in training], training, PENALTIES)
            scores = np.stack(
                [
                    correlation(d[context] @ beta, f.targets[j])
                    for f, d in zip(fields, valid)
                    if f.lab == held
                ]
            )
            for a, value in zip(PENALTIES, field_weights(test) @ scores):
                records.append((method, context, a, held, markers[j], value))
    frame = pd.DataFrame(
        records, columns=["transform", "context", "penalty", "held", "target", "rho"]
    )
    grid = (
        frame.groupby(["transform", "context", "penalty", "held"])
        .rho.mean()
        .unstack()
        .reset_index()
    )
    grid["source_mean"] = grid[list(LABS)].mean(axis=1)
    return grid.sort_values("source_mean", ascending=False, kind="stable").reset_index(
        drop=True
    )


def choose(grid):
    """Choose independent local and spatial winners using only source scores."""
    return {
        label: grid.loc[grid[keep].source_mean.idxmax()]
        for label, keep in (
            ("local", grid.context == "local"),
            ("spatial", grid.context != "local"),
        )
    }


def blend_check(fields, grids):
    """Test whether mixing rank predictions improves *source* validation."""
    nn = [neighbors(f.xy) for f in fields]
    mix = np.linspace(0, 1, 9)
    records = []
    for model in ("local", "spatial"):
        specs = [choose(grids[key])[model] for key in ("standard", "fraction")]
        scores = []
        for j in range(7):
            out = []
            for share, spec in enumerate(specs):
                xs = [
                    features(
                        fractions(f.inputs[j]) if share else f.inputs[j],
                        idx,
                        spec["transform"],
                    )[spec.context]
                    for f, idx in zip(fields, nn)
                ]
                # Each field gets predictions trained solely on the opposite lab.
                beta = {}
                for held in LABS:
                    train = [f for f in fields if f.lab != held]
                    train_x = [x for x, f in zip(xs, fields) if f.lab != held]
                    beta[held] = fit(
                        train_x, [f.targets[j] for f in train], train, [spec.penalty]
                    )
                out.append([ranks(x @ beta[f.lab]) for f, x in zip(fields, xs)])
            per_field = [
                correlation(a * (1 - mix) + b * mix, f.targets[j])
                for a, b, f in zip(*out, fields)
            ]
            scores.append(field_weights(fields) @ np.stack(per_field))
        records.extend((model, a, rho) for a, rho in zip(mix, np.mean(scores, axis=0)))
    return pd.DataFrame(records, columns=["model", "fraction_weight", "source_mean"])


def split_scores(source, tests, grid, matched, pooled_only=False):
    """Compute external scores only for frozen configurations, plus ablations."""
    selected = choose(grid)
    nn = [neighbors(f.xy) for f in source + tests]
    rows = []
    for j, target in enumerate(markers):
        src = [fractions(f.inputs[j]) if matched else f.inputs[j] for f in source]
        all_inputs = src + [f.inputs[j] for f in tests]
        designs = {
            method: [features(x, idx, method) for x, idx in zip(all_inputs, nn)]
            for method in {spec["transform"] for spec in selected.values()}
        }
        for model, spec in selected.items():
            xs = [d[spec.context] for d in designs[spec["transform"]]]
            modes = (
                ("joint",) if pooled_only else ("joint", "Tay", "Coskun", "shuffled")
            )
            for mode in modes:
                if mode == "shuffled" and model == "local":
                    continue
                xs_mode = []
                for i, x in enumerate(xs):
                    if mode == "shuffled":
                        # Permute all contextual columns together within field.
                        order = np.random.default_rng(130 + i).permutation(len(x))
                        stop = 24 if spec.context == "quadratic" else x.shape[1]
                        x = np.column_stack((x[:, :6], x[order, 6:stop], x[:, stop:]))
                    xs_mode.append(x)
                inds = [
                    i
                    for i, f in enumerate(source)
                    if mode in ("joint", "shuffled") or mode == f.lab
                ]
                beta = fit(
                    [xs_mode[i] for i in inds],
                    [source[i].targets[j] for i in inds],
                    [source[i] for i in inds],
                    [spec.penalty],
                )
                for f, xt in zip(tests, xs_mode[len(source) :]):
                    rho = correlation(xt @ beta, f.targets[j])[0]
                    rows.append((model, mode, target, f.name, rho))
    return pd.DataFrame(rows, columns=["model", "training", "marker", "section", "rho"])


def score_external(source, grids, args):
    for name, digest in manifest().items():
        if name.endswith(".h5ad"):
            verify_file(args.data / name, digest)
    original = list(external_fields(args.data, False))
    visible = list(external_fields(args.data, True))
    pieces = []
    for name, tests, key in [
        ("supplied", original, "standard"),
        ("visible_test_only", visible, "standard"),
        ("visible_both", visible, "fraction"),
    ]:
        frame = split_scores(source, tests, grids[key], key == "fraction")
        frame.insert(0, "inputs", name)
        pieces.append(frame)
    # Cross over selected settings and source preprocessing for attribution.
    # Evaluate on exactly the same visible-only external inputs.
    for name, key, matched in [
        ("visible_test_only_fraction_settings", "fraction", False),
        ("visible_both_standard_settings", "standard", True),
    ]:
        frame = split_scores(source, visible, grids[key], matched, pooled_only=True)
        frame.insert(0, "inputs", name)
        pieces.append(frame)
    report = pd.concat(pieces, ignore_index=True)
    report.to_csv(args.out / "sections.csv", index=False, float_format="%.8f")
    summary = report.groupby(["inputs", "training", "model"]).rho.mean().unstack()
    summary.to_csv(args.out / "summary.csv", float_format="%.8f")
    print(summary.round(6).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/search/transfer"))
    p.add_argument("--source-only", action="store_true")
    args = p.parse_args()
    for name, digest in manifest().items():
        if not name.endswith(".h5ad"):
            verify_file(args.data / name, digest)
    args.out.mkdir(parents=True, exist_ok=True)
    source = source_fields(args.data)
    configs = {}
    for kind in ("standard", "fraction", "noisy", "noisy_fraction"):
        grid = select_grid(source, kind.endswith("fraction"), kind.startswith("noisy"))
        grid.to_csv(args.out / f"search_{kind}.csv", index=False, float_format="%.8f")
        configs[kind] = grid
        print(kind, flush=True)
        print(pd.DataFrame(choose(grid)).T.to_string(), flush=True)
    blend_check(source, configs).to_csv(
        args.out / "source_blend.csv", index=False, float_format="%.8f"
    )
    if args.source_only:
        return
    score_external(source, configs, args)


if __name__ == "__main__":
    main()
