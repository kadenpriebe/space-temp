"""Test transfer of relative marker abundance across two unpaired tonsil studies."""

import gzip

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata

panel = ["CD3", "CD4", "CD8", "CD20", "CD21", "CD27", "CD38", "PD1"]


def fcs(file, full=False):
    # Reader limited to the unscaled per-field exports supplied with scSpaMet
    b = file.read_bytes()
    start, end, first, last = [int(b[i : i + 8]) for i in range(10, 42, 8)]
    s = b[start : end + 1].decode()
    parts = s[1:].split(s[0])
    d = dict(zip(parts[::2], parts[1::2]))
    assert d["$DATATYPE"] == "F" and d["$BYTEORD"] == "1,2,3,4"
    n = int(d["$PAR"])
    names = [d[f"$P{i}N"] for i in range(1, n + 1)]
    mat = np.frombuffer(b[first : last + 1], "<f4").reshape(int(d["$TOT"]), n)
    f = pd.DataFrame(mat, columns=names)
    if full:
        return f
    return f[panel + ["CD86", "X", "Y"]]


def prox(z, section):
    def read(suffix):
        key = next(i for i in z.getnames() if i.endswith(section + suffix))
        return gzip.open(z.extractfile(key))

    a = pd.read_csv(read("-PLA_count_matrix.txt.gz"), sep="\t", index_col=0)
    pos = pd.read_csv(read("_tissue_positions.csv.gz"), index_col="barcode")
    bar = pd.read_csv(read("_barcodes.tsv.gz"), header=None)[0]
    assert set(a.columns) <= set(bar) and a.columns.is_unique
    xy = pos.loc[a.columns, ["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy()
    A, B = [], []
    keep = []
    fixes = {"VCAM1_B": "CD40_A", "CD29_B": "CD279_A", "LFA1_B": "CD11a_A"}

    def name(k):
        k = k.replace("_A", "").replace("_B", "")
        return "PD1" if k == "CD279" else k

    for i, label in enumerate(a.index):
        left, right = label.split(":")
        left = fixes.get(left, left)
        if left.endswith("_B") or right.endswith("_A") or "HLADPRQ" in label:
            continue
        A.append(name(left))
        B.append(name(right))
        keep.append(i)
    assert len(set(zip(A, B))) == len(keep) == 1024
    counts = a.iloc[keep].to_numpy(float)
    incidence = np.array(
        [[(left == k) + (right == k) for left, right in zip(A, B)] for k in panel]
    )
    return xy, counts, incidence


def ranks(v):
    return (rankdata(v, axis=0) - 0.5) / len(v) - 0.5


def examples(data, target):
    if len(data) == 3:
        xy, counts, inc = data
        # A pair involving the hidden protein cannot contribute to ANY input.
        keep = inc[target] == 0
        X = (np.delete(inc, target, axis=0)[:, keep] @ counts[keep]).T
        y = inc[target] @ counts
    else:
        xy, values = data
        X = np.delete(values, target, axis=1)
        y = values[:, target]
    # Input ranks computed separately in each image using only visible channels.
    X = ranks(X)
    nn = cKDTree(xy).query(xy, k=5)[1][:, 1:]
    return np.hstack((X, X[nn].mean(axis=1))), ranks(y)
