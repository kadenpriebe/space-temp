"""Source-only selection of spatial RNA kernels for protein proximity estimates."""

import argparse
import gzip
import tarfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from . import sweep_links as baseline
from .cognate_control import score, tiles
from .download import manifest, verify_file
from .links import genes
from .transfer import panel, prox, ranks

PENALTIES = (0.00003, 0.0001, 0.0005, 0.002, 0.01, 0.05, 0.2)
SCALES = (0.0, 0.25, 1.0)
ARMS = ("rna22", "rna22_depth", "depth", "rna128")
WIDE = 128
ANCHORS = 256


@dataclass
class Section:
    name: str
    donor: str
    xy: np.ndarray
    counts: csr_matrix
    y: np.ndarray | None

    def depth(self):
        return np.asarray(self.counts.sum(axis=1)).ravel().astype(float)

    def rna(self, cols):
        return self.counts[:, cols].toarray() / np.maximum(self.depth()[:, None], 1)


def load(data):
    """Put the 22 reference genes first. Match the existing assay and row order."""
    path = data / "stonsil.tar"
    verify_file(path, manifest()[path.name])
    sections = []
    ids = None
    with tarfile.open(path) as z:
        for code in ("A1", "B1", "D1"):

            def read(suffix, code=code):
                name = next(k for k in z.getnames() if k.endswith(code + suffix))
                return gzip.open(z.extractfile(name))

            xy, pairs, inc = prox(z, code)
            y = (inc @ pairs).T / np.maximum(1, pairs.sum(axis=0))[:, None]
            pla = pd.read_csv(
                read("-PLA_count_matrix.txt.gz"), sep="\t", index_col=0, nrows=0
            )
            barcodes = pd.Index(pd.read_csv(read("_barcodes.tsv.gz"), header=None)[0])
            rows = barcodes.get_indexer(pla.columns)
            if np.any(rows < 0):
                raise ValueError("Missing RNA barcodes")
            features = pd.read_csv(read("_features.tsv.gz"), header=None, sep="\t")
            if ids is None:
                pos = [np.flatnonzero(features[1] == g)[0] for g in genes]
                other = np.delete(np.arange(len(features)), pos)
                order = np.r_[pos, other]
                ids = features[0]
                names = features.iloc[order].reset_index(drop=True)
            elif not ids.equals(features[0]):
                raise ValueError("Inconsistent transcript identifiers")
            # 32-bit counts keep the entire sparse assay small in memory.
            raw = mmread(read("_matrix.mtx.gz")).T.astype(np.int32).tocsr()
            counts = raw[rows][:, order].tocsr()
            del raw
            sections.append(
                Section(code, "D" if code == "D1" else "A+B", xy, counts, y)
            )
    return sections, names


def blocks(train):
    if len(train) > 1:
        return train
    f = train[0]
    indexed = baseline.Field(f.name, f.donor, f.xy, np.arange(len(f.xy)), f.y)
    return [
        Section(b.name, b.donor, b.xy, f.counts[b.x], b.y)
        for b in baseline.inner_fields([indexed])
    ]


def wide_panel(train):
    """Add spatially correlated genes using only the current training RNA."""
    means = np.mean(
        [f.counts.T @ (1 / np.maximum(f.depth(), 1)) / len(f.xy) for f in train], axis=0
    )
    extra = np.argsort(-means[len(genes) :], kind="stable")[:2048] + len(genes)
    per_field = []
    for f in train:
        idx = cKDTree(f.xy).query(f.xy, k=7)[1][:, 1:]
        adjacency = smoother(idx, np.ones_like(idx, dtype=float))
        x = np.log1p(10000 * f.rna(extra))
        x -= x.mean(axis=0)
        per_field.append(
            np.sum(x * (adjacency @ x), axis=0) / np.maximum((x * x).sum(axis=0), 1e-12)
        )
    selected = np.argsort(-np.mean(per_field, axis=0), kind="stable")[
        : WIDE - len(genes)
    ]
    return np.r_[np.arange(len(genes)), extra[selected]]


def inputs(f, arm, cols):
    if arm == "depth":
        return f.depth()[:, None]
    x = f.rna(cols)
    return np.column_stack((x, f.depth())) if arm == "rna22_depth" else x


def smoother(idx, weights):
    n, k = idx.shape
    w = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    return csr_matrix((w.ravel(), idx.ravel(), np.arange(n + 1) * k), shape=(n, n))


def unit(x):
    """Center columns and set mean squared row length to one."""
    x = x - x.mean(axis=0)
    return x / np.maximum(np.sqrt(np.mean((x * x).sum(axis=1))), 1e-12)


def designs(xy, x):
    """Use only RNA and relative distances within a single image."""
    distance, idx = cKDTree(xy).query(xy, k=min(96, len(xy)))
    distance /= np.median(distance[:, 1])
    q = ranks(x)
    log = np.log1p(x / np.maximum(x.mean(axis=0), 1e-12))
    yield "local", unit(np.column_stack((unit(q), unit(log))))
    guide = unit(smoother(idx, np.exp(-0.5 * (distance / 0.8) ** 2)) @ q)
    # Compute pairwise differences only along graph edges, in bounded chunks.
    dist = np.empty_like(distance)
    for i in range(0, len(x), 128):
        rows = slice(i, i + 128)
        diff = guide[rows, None, :] - guide[idx[rows]]
        dist[rows] = np.einsum("nkp,nkp->nk", diff, diff)
    gates = np.exp(-dist / np.maximum(np.median(dist[:, 1:]), 1e-12))
    for mode, gate in (("ordinary", 1.0), ("adaptive", gates)):
        pools = []
        for width in (0.69, 1.45, 2.75):
            weight = np.exp(-0.5 * (distance / width) ** 2) * gate
            weight[:, 0] = 0
            pools.append(smoother(idx, weight))
        for name, z in (("rank", q), ("log", baseline.standardize(log))):
            parts = [z] + [baseline.standardize(pool @ z) for pool in pools]
            yield mode + "_" + name, unit(np.column_stack(parts))


def kernels(train, query):
    """Append Nyström features whose basis comes exclusively from training sites."""
    x = np.vstack(train)
    z = np.vstack(query)
    yield 0.0, x, z
    rng = np.random.default_rng(234)
    size = max(1, ANCHORS // len(train))
    anchors = np.vstack(
        [b[rng.choice(len(b), min(len(b), size), replace=False)] for b in train]
    )
    aa, xa, za = [cdist(a, anchors, "sqeuclidean") for a in (anchors, x, z)]
    for s in SCALES[1:]:
        eig, vec = np.linalg.eigh(np.exp(-s * aa))
        keep = eig > 1e-8
        transform = vec[:, keep] / np.sqrt(eig[keep])
        a = np.exp(-s * xa) @ transform
        b = np.exp(-s * za) @ transform
        center = a.mean(axis=0)
        norm = max(np.linalg.norm(a - center) / np.sqrt(len(a)), 1e-12)
        yield (
            s,
            np.column_stack((x, (a - center) / norm)) / np.sqrt(2),
            np.column_stack((z, (b - center) / norm)) / np.sqrt(2),
        )


def predict(train, query, arm, cols, restrict=None):
    """Fit one ridge path per design. No protein values are needed for prediction."""
    if any(f.y is not None for f in query):
        raise ValueError("Query protein outcomes must be hidden")
    y = np.vstack([ranks(f.y) for f in train])
    w = np.concatenate([np.full(len(f.xy), 1 / len(f.xy) / len(train)) for f in train])
    split = np.cumsum([len(f.xy) for f in query])[:-1]
    gen = [designs(f.xy, inputs(f, arm, cols)) for f in train + query]
    for views in zip(*gen, strict=True):
        key = views[0][0]
        if restrict is not None and not any(k[0] == key for k in restrict):
            continue
        matrices = [x for _, x in views]
        for scale, x, z in kernels(matrices[: len(train)], matrices[len(train) :]):
            penalties = [
                p for p in PENALTIES if restrict is None or (key, scale, p) in restrict
            ]
            if not penalties:
                continue
            center = w @ x
            x = x - center
            z = z - center
            eig, vec = np.linalg.eigh(x.T @ (w[:, None] * x))
            head = z @ vec
            tail = vec.T @ (x.T @ (w[:, None] * y))
            for p in penalties:
                pred = head @ (tail / (eig[:, None] + p))
                yield (key, scale, p), np.split(pred, split)


def tune(train, arm):
    parts = blocks(train)
    scores = {}
    for i, val in enumerate(parts):
        fit = parts[:i] + parts[i + 1 :]
        cols = wide_panel(fit) if arm == "rna128" else np.arange(len(genes))
        truth = ranks(val.y)
        for spec, (pred,) in predict(fit, [replace(val, y=None)], arm, cols):
            scores.setdefault(spec, []).append(baseline.spearman(pred, truth))
    return {k: np.median(np.mean(v, axis=0)) for k, v in scores.items()}


def rules(scores):
    ranked = sorted(scores, key=scores.get, reverse=True)
    spatial = [s for s in ranked if s[0] != "local"]
    return {
        "selected": spatial[:5],
        "local": [s for s in ranked if s[0] == "local"][:5],
        "linear": [s for s in spatial if s[1] == 0][:5],
        "ordinary": [s for s in spatial if s[0].startswith("ordinary")][:5],
        "adaptive": [s for s in spatial if s[0].startswith("adaptive")][:5],
    }


def original(train, query):
    fits = [
        baseline.Field(f.name, f.donor, f.xy, f.rna(np.arange(len(genes))), f.y)
        for f in train
    ]
    selected = baseline.plans(baseline.tune(fits))["molecular_ensemble"]
    encoded = baseline.encode(fits)
    test = [baseline.features(f.xy, f.rna(np.arange(len(genes)))) for f in query]
    return [
        np.mean([ranks(x) for x in arms], axis=0)
        for arms in zip(
            *(baseline.predict(encoded, test, s) for s in selected), strict=True
        )
    ]


def data_rows(test, arm, rule, estimates):
    for f, pred in zip(test, estimates, strict=True):
        block = tiles(f.xy)
        rho = baseline.spearman(pred, ranks(f.y))
        for j, target in enumerate(panel):
            yield (
                arm,
                rule,
                f.donor,
                f.name,
                target,
                rho[j],
                score(pred[:, j], f.y[:, j], block),
            )


def run(fields, names):
    rows, searches, chosen_genes = [], [], []
    for held in sorted({f.donor for f in fields}):
        train = [f for f in fields if f.donor != held]
        test = [f for f in fields if f.donor == held]
        query = [replace(f, y=None) for f in test]
        rows.extend(data_rows(test, "original", "ensemble", original(train, query)))
        for arm in ARMS:
            scores = tune(train, arm)
            plans = rules(scores)
            picked = {spec for plan in plans.values() for spec in plan}
            for spec, rho in scores.items():
                searches.append(
                    (held, arm, *spec, rho, *(int(spec in p) for p in plans.values()))
                )
            cols = np.arange(len(genes))
            if arm == "rna128":
                cols = wide_panel(train)
                for i, j in enumerate(cols, 1):
                    chosen_genes.append((held, i, names.iloc[j, 0], names.iloc[j, 1]))
            estimates = {
                s: [ranks(p) for p in preds]
                for s, preds in predict(train, query, arm, cols, picked)
            }
            for rule, specs in plans.items():
                predictions = [
                    np.mean([estimates[s][i] for s in specs], axis=0)
                    for i in range(len(query))
                ]
                rows.extend(data_rows(test, arm, rule, predictions))
            print("Finished", held, arm, flush=True)
    df = pd.DataFrame(
        rows,
        columns=["inputs", "rule", "held_out", "image", "target", "rho", "within_tile"],
    )
    search = pd.DataFrame(
        searches,
        columns=[
            "held_out",
            "inputs",
            "features",
            "scale",
            "penalty",
            "inner_rho",
            *plans,
        ],
    )
    selection = pd.DataFrame(
        chosen_genes, columns=["held_out", "position", "id", "symbol"]
    )
    return df, search, selection


def summarize(df):
    keys = ["inputs", "rule"]
    metric = ["rho", "within_tile"]
    grouped = df.groupby([*keys, "held_out", "target"])[metric].mean()
    donors = grouped.groupby([*keys, "held_out"]).median()
    targets = grouped.groupby([*keys, "target"]).mean()
    summary = targets.groupby(keys).median()
    return {"summary": summary, "donors": donors, "targets": targets}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/night/rna"))
    args = p.parse_args()
    frame, search, selection = run(*load(args.data))
    tables = summarize(frame)
    print(tables["summary"].round(5))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        t.to_csv(args.out / (name + ".csv"), float_format="%.8f")
    search.to_csv(args.out / "search.csv", index=False, float_format="%.8f")
    selection.to_csv(args.out / "panel.csv", index=False)


if __name__ == "__main__":
    main()
