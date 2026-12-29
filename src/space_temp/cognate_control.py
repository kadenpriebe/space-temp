"""Ablate target-matched RNA features in the paired tonsil benchmark."""

import argparse
import gzip
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.spatial import cKDTree

from .download import manifest, verify_file
from .links import genes
from .sweep_links import features, predict
from .transfer import panel, prox, ranks

DIRECT = {
    "CD3": ("CD3D", "CD3E"),
    "CD4": ("CD4",),
    "CD8": ("CD8A",),
    "CD20": ("MS4A1",),
    "CD21": ("CR2",),
    "CD27": ("CD27",),
    "CD38": ("CD38",),
    "PD1": ("PDCD1",),
}
MARKERS = np.isin(genes, [g for row in DIRECT.values() for g in row])
MODELS = {
    "local": "local/rank",
    "four": "spatial/four",
    "multiscale": "spatial/rank_three",
}


def masks(marker):
    own = np.isin(genes, DIRECT[marker])
    return {
        "full": np.ones(len(genes), dtype=bool),
        "only_own": own,
        "omit_own": ~own,
        "omit_all": ~MARKERS,
    }


def read_counts(z, section):
    """Same row order as links.rna, keeping integer counts for depth subtraction."""

    def read(suffix):
        key = next(k for k in z.getnames() if k.endswith(section + suffix))
        return gzip.open(z.extractfile(key))

    xy, pairs, inc = prox(z, section)
    ids = pd.read_csv(
        read("-PLA_count_matrix.txt.gz"), sep="\t", index_col=0, nrows=0
    ).columns
    barcodes = pd.Index(pd.read_csv(read("_barcodes.tsv.gz"), header=None)[0])
    labels = pd.Index(pd.read_csv(read("_features.tsv.gz"), sep="\t", header=None)[1])
    pos = [np.where(labels == g)[0][0] for g in genes]
    matrix = mmread(read("_matrix.mtx.gz")).tocsr()
    idx = barcodes.get_indexer(ids)
    if np.any(idx < 0):
        raise ValueError("Missing RNA barcodes")
    total = np.asarray(matrix.sum(axis=0)).ravel()[idx]
    counts = matrix[pos, :][:, idx].toarray().T
    y = (inc @ pairs).T / np.maximum(1, pairs.sum(axis=0))[:, None]
    return xy, counts, total, y


def scaled(counts, total, subtract):
    depth = total - counts[:, MARKERS].sum(axis=1) if subtract else total
    return counts / np.maximum(depth[:, None], 1)


def design(xy, x):
    # These three representations operate independently on each gene. A removed
    # gene's entire column is masked in the local and every neighborhood block.
    designs = features(xy, x)
    return {m: designs[key] for m, key in MODELS.items()}


def masked(designs, keep):
    return {m: x[:, np.tile(keep, x.shape[1] // len(keep))] for m, x in designs.items()}


def tiles(xy):
    distance = cKDTree(xy).query(xy, k=2)[0][:, 1]
    tile = np.floor((xy - xy.min(axis=0)) / (8 * np.median(distance)))
    return np.unique(tile, axis=0, return_inverse=True)[1].ravel()


def score(pred, y, block):
    """Whole-image Spearman, or Pearson on tile-demeaned, whole-image ranks."""
    z = ranks(np.column_stack([pred, y]))
    if block is not None:
        means = np.zeros((block.max() + 1, 2))
        np.add.at(means, block, z)
        z = z - means[block] / np.bincount(block)[block, None]
    return np.corrcoef(z.T)[0, 1]


def evaluate(records):
    rows = []
    for subtract in (False, True):
        norm = "exclude_nine" if subtract else "original"
        encoded = [
            (donor, name, design(xy, scaled(counts, total, subtract)), y, tiles(xy))
            for donor, name, (xy, counts, total, y) in records
        ]
        for j, marker in enumerate(panel):
            for arm, keep in masks(marker).items():
                fields = [
                    (d, name, masked(xs, keep), y[:, j], tile)
                    for d, name, xs, y, tile in encoded
                ]
                for held in sorted({f[0] for f in fields}):
                    train = [
                        (xs, ranks(y[:, None]))
                        for d, _, xs, y, _ in fields
                        if d != held
                    ]
                    test = [f for f in fields if f[0] == held]
                    for m in MODELS:
                        predictions = predict(train, [f[2] for f in test], (m, 0.005))
                        for p, (_, image, _, y, tile) in zip(
                            predictions, test, strict=True
                        ):
                            rows.append(
                                (
                                    norm,
                                    m,
                                    arm,
                                    held,
                                    image,
                                    marker,
                                    score(p, y, None),
                                    score(p, y, tile),
                                )
                            )
    return pd.DataFrame(
        rows,
        columns=[
            "normalization",
            "model",
            "panel",
            "held_out",
            "image",
            "target",
            "rho",
            "within_tile",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs/search/cognate"))
    args = parser.parse_args()
    path = args.data / "stonsil.tar"
    verify_file(path, manifest()[path.name])
    with tarfile.open(path) as z:
        records = [
            ("D" if key == "D1" else "A+B", key, read_counts(z, key))
            for key in ["A1", "B1", "D1"]
        ]
    frame = evaluate(records)
    keys = ["normalization", "model", "panel"]
    scores = ["rho", "within_tile"]
    by_donor = frame.groupby(keys + ["target", "held_out"])[scores].mean()
    by_target = by_donor.groupby(keys + ["target"]).mean()
    summary = by_target.groupby(keys).median()
    print(summary.round(5))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in [
        ("summary", summary),
        ("targets", by_target),
        ("donors", by_donor.groupby(keys + ["held_out"]).median()),
    ]:
        table.to_csv(args.out / (name + ".csv"), float_format="%.8f")


if __name__ == "__main__":
    main()
