"""Redesign the RNA panel on training tissue only, holding channel count fixed."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import night_rna as nr
from . import sweep_links as baseline
from .cognate_control import MARKERS
from .links import genes
from .transfer import ranks

SIZE = len(genes)
CONTROLS = 64


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=0), 1e-12)


def profiles(train):
    """Compute candidate summaries from training RNA alone."""
    means = np.mean(
        [f.counts.T @ (1 / np.maximum(f.depth(), 1)) / len(f.xy) for f in train], axis=0
    )
    extra = SIZE + np.argsort(-means[SIZE:], kind="stable")[:4096]
    cols = np.r_[np.arange(SIZE), extra]
    x = np.empty((sum(len(f.xy) for f in train), len(cols)))
    spatial = np.zeros(len(cols))
    row = 0
    for f in train:
        idx = cKDTree(f.xy).query(f.xy, k=7)[1][:, 1:]
        neighbors = nr.smoother(idx, np.ones_like(idx, dtype=float))
        counts = f.counts[:, cols].tocsc()
        depth = np.maximum(f.depth()[:, None], 1)
        for start in range(0, len(cols), 256):
            sl = slice(start, start + 256)
            q = ranks(counts[:, sl].toarray() / depth)
            mean = neighbors @ q
            spatial[sl] += (q * mean).sum(axis=0) / np.maximum(
                (q * q).sum(axis=0), 1e-12
            )
            x[row : row + len(q), sl] = normalize(q + mean)
        row += len(f.xy)
    return cols, means, x / np.sqrt(len(train)), spatial / len(train)


def greedy(x, spatial, labels=None, anchors=()):
    """Project out selected profiles using an orthonormal basis."""
    basis = np.zeros((len(x), SIZE))
    remaining = np.einsum("ij,ij->j", x, x)
    residual = None if labels is None else labels.copy()
    selected = []
    for i in range(SIZE):
        if i < len(anchors):
            j = anchors[i]
        else:
            if residual is None:
                gain = spatial * remaining
            else:
                strength = x.T @ normalize(residual)
                gain = (strength * strength).sum(axis=1) / (remaining + 0.1)
            gain[remaining < 1e-8] = -np.inf
            if not np.any(np.isfinite(gain)):
                raise ValueError("Too few independent RNA profiles")
            j = int(np.argmax(gain))
        selected.append(j)
        q = basis[:, :i]
        b = x[:, j] - q @ (q.T @ x[:, j])
        if np.linalg.norm(b) > 1e-8:
            b = b / np.linalg.norm(b)
            basis[:, i] = b
            remaining = np.maximum(0, remaining - (x.T @ b) ** 2)
            if residual is not None:
                residual -= np.outer(b, b @ residual)
        remaining[j] = 0
    return np.array(selected)


def match(means, chosen, rng):
    """Match each chosen gene by mean expression without replacement."""
    available = means > 0
    available[chosen] = False
    logs = np.log2(np.maximum(means, 1e-12))
    drawn = []
    gaps = []
    for j in chosen[np.argsort(-means[chosen], kind="stable")]:
        gap = np.abs(logs - logs[j])
        gap[~available] = np.inf
        k = min(12, available.sum())
        if k < 1:
            raise ValueError("Not enough genes to match this panel")
        nearest = np.argpartition(gap, k - 1)[:k]
        p = np.exp(-(gap[nearest] - gap[nearest].min()) / 0.1)
        idx = rng.choice(nearest, p=p / p.sum())
        drawn.append(idx)
        gaps.append(gap[idx])
        available[idx] = False
    return np.array(drawn), np.array(gaps)


def select(train, seed):
    """No held-out specimen or processed test expression enters here."""
    cols, means, x, spatial = profiles([replace(f, y=None) for f in train])
    labels = np.vstack([normalize(ranks(f.y)) for f in train]) / np.sqrt(len(train))
    alternatives = {
        ("original", 0): np.arange(SIZE),
        ("spatial", 0): cols[greedy(x, spatial)],
        ("supervised", 0): cols[greedy(x, spatial, labels)],
        ("anchored", 0): cols[greedy(x, spatial, labels, np.flatnonzero(MARKERS))],
    }
    rng = np.random.default_rng(seed)
    match_info = []
    for method in ("spatial", "supervised"):
        for draw in range(1, CONTROLS + 1):
            control, gaps = match(means, alternatives[method, 0], rng)
            alternatives[method + "_matched", draw] = control
            match_info.append(
                (method, draw, np.median(gaps), np.quantile(gaps, 0.9), np.max(gaps))
            )
    return alternatives, match_info


class Map:
    """Cache depth and neighborhood operators without any protein outcomes."""

    def __init__(self, section):
        self.counts = section.counts.tocsc()
        self.depth = section.depth()
        dist, idx = cKDTree(section.xy).query(section.xy, k=min(60, len(section.xy)))
        dist /= np.median(dist[:, 1])
        self.pools = []
        for width in (0.69, 1.45, 2.75):
            weights = np.exp(-0.5 * (dist / width) ** 2)
            weights[:, 0] = 0
            self.pools.append(nr.smoother(idx, weights))

    def design(self, cols, scope):
        x = self.counts[:, cols].toarray()
        total = x.sum(axis=1) if scope == "panel" else self.depth
        q = ranks(x / np.maximum(total[:, None], 1))
        return np.column_stack([q] + [baseline.standardize(p @ q) for p in self.pools])


def predict(train, labels, query):
    y = np.vstack(labels)
    w = np.concatenate([np.full(len(f), 1 / len(f) / len(train)) for f in train])
    x = np.vstack(train)
    mean = w @ x
    x -= mean
    gram = x.T @ (w[:, None] * x)
    cov = x.T @ (w[:, None] * y)
    weights = [
        np.linalg.solve(gram + p * np.eye(len(gram)), cov) for p in baseline.PENALTIES
    ]
    return [np.mean([ranks((f - mean) @ b) for b in weights], axis=0) for f in query]


def run(fields, names):
    rows, choices, matches = [], [], []
    for fold, held in enumerate(sorted({f.donor for f in fields})):
        train = [f for f in fields if f.donor != held]
        panels, info = select(train, 301 + fold)
        matches.extend((held, *v) for v in info)
        test = [f for f in fields if f.donor == held]
        data = [Map(replace(f, y=None)) for f in train + test]
        labels = [ranks(f.y) for f in train]
        for (method, draw), cols in panels.items():
            if not draw:
                choices.extend(
                    (held, method, i, names.iloc[j, 0], names.iloc[j, 1])
                    for i, j in enumerate(cols, 1)
                )
            for scope in ("library", "panel"):
                matrices = [f.design(cols, scope) for f in data]
                models = {"neighbors": matrices}
                if not draw:
                    models["local"] = [m[:, :SIZE] for m in matrices]
                for model, x in models.items():
                    preds = predict(x[: len(train)], labels, x[len(train) :])
                    rows.extend(
                        (scope, draw, *r)
                        for r in nr.data_rows(test, method, model, preds)
                    )
        print("Finished", held, flush=True)
    return (
        pd.DataFrame(
            rows,
            columns=[
                "normalization",
                "draw",
                "panel",
                "model",
                "held_out",
                "image",
                "target",
                "rho",
                "within_tile",
            ],
        ),
        pd.DataFrame(
            choices, columns=["held_out", "panel", "position", "id", "symbol"]
        ),
        pd.DataFrame(
            matches,
            columns=[
                "held_out",
                "panel",
                "draw",
                "median_abs_log2",
                "p90_abs_log2",
                "max_abs_log2",
            ],
        ),
    )


def summarize(frame):
    group = ["normalization", "model", "panel"]
    keys = [*group, "draw"]
    metrics = ["rho", "within_tile"]
    by_target_donor = frame.groupby([*keys, "target", "held_out"])[metrics].mean()
    donors = by_target_donor.groupby([*keys, "held_out"]).median()
    targets = by_target_donor.groupby([*keys, "target"]).mean()
    scores = targets.groupby(keys).median()
    # Keep the empirical median over random panels distinct from biological replication.
    controls = scores.loc[scores.index.get_level_values("draw") > 0]
    return {
        "summary": scores.groupby(group).median(),
        "donors": donors.groupby([*group, "held_out"]).median(),
        "targets": targets.groupby([*group, "target"]).median(),
        "controls": controls,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/night/panel"))
    args = p.parse_args()
    frame, choices, matches = run(*nr.load(args.data))
    tables = summarize(frame)
    args.out.mkdir(parents=True, exist_ok=True)
    for key, df in tables.items():
        df.to_csv(args.out / (key + ".csv"), float_format="%.8f")
    choices.to_csv(args.out / "panels.csv", index=False)
    matches.to_csv(args.out / "matching.csv", index=False, float_format="%.8f")
    print(tables["summary"].round(5))


if __name__ == "__main__":
    main()
