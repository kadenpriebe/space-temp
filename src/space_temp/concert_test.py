"""Three-assay experiment built around CONCERT's NicheDescriptor, trained from scratch."""

import argparse
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from .concert_niche import NicheDescriptor
from .download import verify_dataset
from .external import cols, markers, read, visible_fraction
from .transfer import fcs, prox, ranks

torch.set_num_threads(2)


def load_inputs(root, visible_only=False):
    samples = []
    with tarfile.open(root / "stonsil.tar") as z:
        for label in ["A1", "B1", "D1"]:
            xy, c, inc = prox(z, label)
            inc = inc[cols, :]
            examples = []
            for j in range(7):
                keep = inc[j] == 0
                x = (np.delete(inc, j, axis=0)[:, keep] @ c[keep]).T
                examples.append((ranks(x), ranks(inc[j] @ c)))
            samples.append(("Tay", label, xy, examples))

    def add(lab, label, xy, values):
        v = ranks(values)
        samples.append(
            (lab, label, xy, [(np.delete(v, j, axis=1), v[:, j]) for j in range(7)])
        )

    for f in sorted(root.glob("Donor?_*.fcs")):
        df = fcs(f)
        g = df.groupby([df.X.floordiv(50), df.Y.floordiv(50)])
        means = g[markers].mean().loc[g.size() >= 5]
        add("Coskun", f.stem, np.array(means.index.tolist()), means.to_numpy(float))
    assert len(samples) == 14
    for sid, section in [("GSM8195499", "A1"), ("GSM8195501", "D1")]:
        xy, values = read(root, sid, section)
        if visible_only:
            _, unlogged = read(root, sid, section, undo_transform=True)
            examples = [
                (ranks(visible_fraction(unlogged, j)), ranks(values[:, j]))
                for j in range(7)
            ]
            samples.append(("SpatialGlue", sid, xy, examples))
        else:
            add("SpatialGlue", sid, xy, values)
    return samples


def aggregate(coords, values):
    # Equivalent to the upstream distance pooling with k=4, before the affine projection.
    # Normalization only uses each field's spatial coordinates.
    spacing = np.median(cKDTree(coords).query(coords, k=2)[0][:, 1])
    p = torch.tensor((coords - coords.mean(0)) / spacing, dtype=torch.float32)
    x = torch.tensor(values, dtype=torch.float32)
    with torch.no_grad():
        # Apply the original code once with identity projection and expose both halves.
        # With fixed inputs and no dispersion, the neighbor mean commutes with a learned affine projection.
        sampler = NicheDescriptor(x.shape[1], out_dim=1, hidden=16, k=4)
        sampler.proj = torch.nn.Identity()
        sampler.pool = torch.nn.Identity()
        avg = sampler(x, p)[:, x.shape[1] :]
        # Unit-test the cached path against an unchanged upstream forward call per field.
        model = NicheDescriptor(6, out_dim=1, hidden=16, k=4)
        reference = model(x[:, :6], p).flatten()
        cached = forward(model, x[:, :6], avg[:, :6])
        torch.testing.assert_close(cached, reference, atol=2e-6, rtol=1e-5)
    return avg


def forward(model, x, xn):
    return model.pool(torch.cat((model.proj(x), model.proj(xn)), dim=1)).flatten()


def pack(samples):
    result = []
    for k, (lab, field, xy, examples) in enumerate(samples):
        x = np.hstack([x for x, _ in examples])
        avg = aggregate(xy, x)
        rng = np.random.default_rng(130 + k)
        perm = avg[rng.permutation(len(x))]
        stacked = []
        for j, (a, b) in enumerate(examples):
            span = slice(j * 6, j * 6 + 6)
            center = torch.tensor(a, dtype=torch.float32)
            stacked.append(
                {
                    "local": center,
                    "spatial": avg[:, span],
                    "shuffled": perm[:, span],
                    "y": torch.tensor(b, dtype=torch.float32),
                }
            )
        result.append((lab, field, stacked))
    return result


def run(source, test, seed, mode, j):
    torch.manual_seed(seed)
    model = NicheDescriptor(6, out_dim=1, hidden=16, k=4)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)

    def cat(col):
        return torch.cat([ex[j][col] for _, _, ex in source])

    x, n, y = cat("local"), cat(mode), cat("y")
    # Balance laboratories, then donors, then fields, then positions.
    weights = []
    for lab, field, ex in source:
        subject_weight = {"A1": 0.25, "B1": 0.25, "D1": 0.5}.get(
            field, 0.5 / (5 if field.startswith("DonorA") else 6)
        )
        weights.append(torch.full_like(ex[j]["y"], subject_weight / len(ex[j]["y"])))
    w = torch.cat(weights)
    w = w / w.sum()
    if seed == -1:
        design = x if mode == "local" else torch.cat([x, n], dim=1)
        mu = w @ design
        design = design - mu
        beta = torch.linalg.solve(
            design.T @ (w[:, None] * design) + 0.005 * torch.eye(design.shape[1]),
            design.T @ (w * y),
        )
        return [
            (
                (
                    ex[j]["local"]
                    if mode == "local"
                    else torch.cat([ex[j]["local"], ex[j][mode]], dim=1)
                )
                - mu
            ).numpy()
            @ beta.numpy()
            for _, _, ex in test
        ]
    for _ in range(60):
        opt.zero_grad()
        loss = (w * (forward(model, x, n) - y).square()).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return [
            forward(model, ex[j]["local"], ex[j][mode]).numpy() for _, _, ex in test
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs/concert_test"))
    parser.add_argument(
        "--visible-only",
        action="store_true",
        help="Sensitivity test with external inputs rescaled over six visible proteins only",
    )
    a = parser.parse_args()
    verify_dataset(a.data)
    a.out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(99)
    packed = pack(load_inputs(a.data, a.visible_only))
    test = [s for s in packed if s[0] == "SpatialGlue"]
    rows = []
    for variant in ["joint", "Tay", "Coskun"]:
        source = [
            s
            for s in packed
            if s[0] != "SpatialGlue" and (variant == "joint" or s[0] == variant)
        ]
        for j, target in enumerate(markers):
            for mode in (
                ["local", "spatial", "shuffled"] if variant == "joint" else ["spatial"]
            ):
                preds = [run(source, test, seed, mode, j) for seed in (11, 22, 33)]
                for i, (_, field, ex) in enumerate(test):
                    scores = [
                        spearmanr(v[i], ex[j]["y"].numpy()).statistic for v in preds
                    ]
                    scores.append(
                        spearmanr(
                            np.mean([v[i] for v in preds], axis=0), ex[j]["y"].numpy()
                        ).statistic
                    )
                    rows.append([variant, target, mode, field] + scores)
        print("Finished", variant, flush=True)
    source = [s for s in packed if s[0] != "SpatialGlue"]
    linear = []
    for j, target in enumerate(markers):
        for mode in ["local", "spatial"]:
            preds = run(source, test, -1, mode, j)
            for v, (_, field, ex) in zip(preds, test):
                linear.append(
                    [target, mode, field, spearmanr(v, ex[j]["y"].numpy()).statistic]
                )
    linear = pd.DataFrame(linear, columns=["target", "mode", "section", "rho"])
    linear.to_csv(a.out / "ridge_joint.csv", index=False, float_format="%.7f")
    print(linear.groupby("mode").rho.mean())
    frame = pd.DataFrame(
        rows,
        columns=[
            "training",
            "target",
            "mode",
            "section",
            "seed11",
            "seed22",
            "seed33",
            "rho",
        ],
    )
    frame.to_csv(a.out / "concert_by_section.csv", index=False, float_format="%.7f")
    agg = frame.groupby(["training", "mode", "target"]).rho.mean().unstack("target")
    agg["mean"] = agg.mean(axis=1)
    agg.to_csv(a.out / "concert_summary.csv", float_format="%.7f")
    print(agg.round(3).to_string())


if __name__ == "__main__":
    main()
