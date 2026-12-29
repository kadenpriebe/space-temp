"""Fit each observed end of a proposed RNA to protein to ion bridge separately."""

import argparse
import gzip
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.spatial import cKDTree

from .download import verify_dataset
from .transfer import fcs, panel, prox, ranks

genes = [
    "CD3D",
    "CD4",
    "CD8A",
    "MS4A1",
    "CR2",
    "CD27",
    "CD38",
    "PDCD1",
    "CD3E",
    "CD79A",
    "CXCR4",
    "CXCR5",
    "CD19",
    "BCL6",
    "MKI67",
    "AICDA",
    "CD74",
    "CD14",
    "JCHAIN",
    "CD83",
    "IL7R",
    "PTPRC",
]


def rna(z, label):
    def read(suffix):
        key = next(i for i in z.getnames() if i.endswith(label + suffix))
        return gzip.open(z.extractfile(key))

    xy, counts, inc = prox(z, label)
    ids = pd.read_csv(
        read("-PLA_count_matrix.txt.gz"), sep="\t", index_col=0, nrows=0
    ).columns
    bar = pd.Index(pd.read_csv(read("_barcodes.tsv.gz"), header=None)[0])
    names = pd.Index(pd.read_csv(read("_features.tsv.gz"), sep="\t", header=None)[1])
    pos = [np.where(names == g)[0][0] for g in genes]
    mat = mmread(read("_matrix.mtx.gz")).tocsr()
    cols = bar.get_indexer(ids)
    assert min(cols) >= 0
    depth = np.asarray(mat.sum(axis=0)).ravel()[cols]
    X = mat[pos, :][:, cols].toarray().T / np.maximum(depth[:, None], 1)
    # Divide each abundance proxy by total directed read pairs to limit capture effects.
    Y = (inc @ counts).T / np.maximum(1, counts.sum(axis=0))[:, None]
    return xy, X, Y


def ions(path):
    d = fcs(path, True)
    ion = list(d.columns[26:215])
    g = d.groupby([d.X.floordiv(50), d.Y.floordiv(50)])
    m = g[panel + ion].mean().loc[g.size() >= 5]
    return (np.array(m.index.tolist()), m[panel].to_numpy(), m[ion].to_numpy()), ion


def analyze(sets, targets, source):
    rows = []
    pack = {}
    for key, (donor, (xy, x, y)) in sets.items():
        knn = cKDTree(xy).query(xy, k=5)[1][:, 1:]
        x = ranks(x)
        pack[key] = (donor, x, np.hstack((x, x[knn].mean(axis=1))), ranks(y))
    for test, (held, x, xn, y) in pack.items():
        train = [rec for rec in pack.values() if rec[0] != held]

        def predict(col, train=train, x=x, test=test):
            features = np.vstack([item[col] for item in train])
            outputs = np.vstack([item[3] for item in train])
            w = np.hstack(
                [np.full(len(item[1]), 1 / len(item[1]) / len(train)) for item in train]
            )
            m = w @ features
            features = features - m
            beta = np.linalg.solve(
                features.T @ (w[:, None] * features)
                + 0.005 * np.eye(features.shape[1]),
                features.T @ (w[:, None] * outputs),
            )
            cov = features.T @ (w[:, None] * outputs)
            index = np.argmax(np.abs(cov), axis=0)
            single = (
                x[:, index] * np.sign(cov[index, np.arange(len(index))])
                if col == 1
                else None
            )
            return (pack[test][col] - m) @ beta, single

        local, single = predict(1)
        spatial, _ = predict(2)

        def score(A, y=y):
            Z = ranks(A)
            den = np.sqrt((Z**2).sum(axis=0) * (y**2).sum(axis=0))
            return np.divide(
                (Z * y).sum(axis=0), den, out=np.full(len(den), np.nan), where=den > 0
            )

        for name, base, a, b in zip(
            targets, score(single), score(local), score(spatial)
        ):
            rows.append([source, test, held, len(x), name, base, a, b])
    return pd.DataFrame(
        rows,
        columns=[
            "task",
            "image",
            "held_out",
            "locations",
            "target",
            "single",
            "local",
            "spatial",
        ],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/links"))
    a = p.parse_args()
    verify_dataset(a.data)
    a.out.mkdir(exist_ok=True, parents=True)
    mass = {}
    for path in sorted(a.data.glob("Donor?_*.fcs")):
        t, names = ions(path)
        mass[path.stem] = (path.stem[5], t)
    assert len(mass) == 11
    b = analyze(mass, names, "protein_to_mass")
    with tarfile.open(a.data / "stonsil.tar") as z:
        paired = {
            s: ("D" if s == "D1" else "A+B", rna(z, s)) for s in ["A1", "B1", "D1"]
        }
    c = analyze(paired, panel, "rna_to_protein")
    out = pd.concat([b, c], ignore_index=True)
    out.to_csv(a.out / "link_images.csv", index=False, float_format="%.6f")
    metrics = ["single", "local", "spatial"]
    grouped = out.groupby(["task", "target", "held_out"])[metrics].mean()
    grouped.to_csv(a.out / "link_donors.csv", float_format="%.6f")
    means = grouped.groupby(["task", "target"]).mean()
    means.to_csv(a.out / "link_targets.csv", float_format="%.6f")
    print(means.loc["rna_to_protein"].round(3))
    print(means.groupby(level=0).median().round(3))


if __name__ == "__main__":
    main()
