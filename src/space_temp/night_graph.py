"""Train graph regressors on RNA with model selection confined to the source donor."""

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from torch import nn

from . import cognate_control as tile
from . import sweep_links as base
from .transfer import panel, ranks

CONFIGS = list(
    itertools.product(
        ("rank", "mixed"), (1, 2), ("short", "long"), (0.10, 0.40), ("square", "corr")
    )
)
CHECKS = (16, 40, 80, 140, 220)
SEEDS = (213, 557, 947)
KEYS = ["input", "rounds", "range", "dropout", "loss"]


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


@dataclass
class Map:
    name: str
    x: torch.Tensor
    edges: tuple


def inputs(name, xy, signal, code, span, mode):
    """Each field has its own ranks and neighborhoods. Never accept protein values."""
    q = ranks(signal) * np.sqrt(12)
    if code == "mixed":
        log = np.log1p(signal / np.maximum(signal.mean(axis=0), 1e-9))
        q = np.column_stack((q, base.standardize(log) * np.sqrt(12)))
    if mode == "cell":
        return Map(name, tensor(q), (None, None))
    pairs = {
        "short": ((6, 0.69), (20, 1.45)),
        "long": ((16, 1.35), (60, 3.10)),
        "extended": ((32, 2.0), (160, 5.50)),
    }
    neighbors = 161 if span == "extended" else 61
    dist, idx = cKDTree(xy).query(xy, k=min(len(xy), neighbors))
    dist = dist[:, 1:] / np.median(dist[:, 1])
    idx = idx[:, 1:]
    if mode == "shuffled":
        perm = np.random.default_rng(872).permutation(len(xy))
        dist, idx = dist[perm], idx[perm]
    elif mode != "graph":
        raise ValueError("Unknown mode")
    edges = []
    for count, width in pairs[span]:
        d, j = dist[:, :count], idx[:, :count]
        w = np.exp(-0.5 * (d / width) ** 2)
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        indices = np.stack([np.repeat(np.arange(len(q)), j.shape[1]), j.ravel()])
        edges.append(
            torch.sparse_coo_tensor(
                indices, tensor(w.ravel()), (len(q), len(q))
            ).coalesce()
        )
    return Map(name, tensor(q), tuple(edges))


class SpatialNet(nn.Module):
    def __init__(self, d, rounds, dropout, out):
        super().__init__()
        self.local = nn.Linear(d, 32)
        self.layers = nn.ModuleList(nn.Linear(96, 32) for _ in range(rounds))
        self.drop = nn.Dropout(dropout)
        self.predict = nn.Linear(32 * (1 + rounds), out)

    def forward(self, field):
        h = nn.functional.silu(self.local(field.x))
        parts = [h]
        for layer in self.layers:
            messages = [
                h if op is None else torch.sparse.mm(op, h) for op in field.edges
            ]
            h = nn.functional.silu(layer(self.drop(torch.cat([h, *messages], dim=1))))
            parts.append(h)
        return self.predict(self.drop(torch.cat(parts, dim=1)))


def loss(pred, y, objective):
    if objective == "square":
        return (pred - y).square().mean()
    # Every training block contributes one average over its targets.
    return (
        1
        - nn.functional.cosine_similarity(
            pred - pred.mean(0), y - y.mean(0), dim=0, eps=1e-7
        ).mean()
    )


def learn(train, queries, spec, mode="graph", checks=CHECKS, seeds=SEEDS):
    code, rounds, span, dropout, objective = spec
    train_maps = [inputs(f.name, f.xy, f.x, code, span, mode) for f in train]
    test_maps = [inputs(name, xy, x, code, span, mode) for name, xy, x in queries]
    if {g.name for g in train_maps} & {g.name for g in test_maps}:
        raise ValueError("Mixed train and query identities")
    targets = [tensor(ranks(f.y) * np.sqrt(12)) for f in train]
    out = {step: [] for step in checks}
    for seed in seeds:
        torch.manual_seed(seed)
        net = SpatialNet(train_maps[0].x.shape[1], rounds, dropout, targets[0].shape[1])
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.03)
        for step in range(1, max(checks) + 1):
            optimizer.zero_grad(set_to_none=True)
            for g, y in zip(train_maps, targets, strict=True):
                (loss(net(g), y, objective) / len(train_maps)).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
            if step in out:
                net.eval()
                with torch.inference_mode():
                    out[step].append([ranks(net(g).numpy()) for g in test_maps])
                net.train()
    return {
        step: [np.mean(pred, axis=0) for pred in zip(*items, strict=True)]
        for step, items in out.items()
    }


def choose(grid, k=5):
    # Preserve only the best checkpoint per configuration. Never read the outer table.
    ordered = grid.sort_values(
        ["inner", "config", "step"], ascending=[False, True, True], kind="stable"
    )
    return ordered.drop_duplicates("config").head(k)


def source_task(field_set, index, configs=CONFIGS, checks=CHECKS):
    spec = configs[index]
    blocks = base.inner_fields(field_set)
    scores = {}
    for i, g in enumerate(blocks):
        train = blocks[:i] + blocks[i + 1 :]
        output = learn(train, [(g.name, g.xy, g.x)], spec, checks=checks)
        for step, pred in output.items():
            scores.setdefault(step, []).append(base.spearman(pred[0], ranks(g.y)))
    rows = []
    for step, cells in scores.items():
        rho = np.mean(cells, axis=0)
        rows.append([index, *spec, step, np.median(rho), *rho])
    return rows


def baseline(train, queries):
    winner = base.plans(base.tune(train))["molecular_ensemble"]
    fit = base.encode(train)
    features = [base.features(xy, x) for _, xy, x in queries]
    forecasts = [base.predict(fit, features, s) for s in winner]
    return [
        np.mean([ranks(x) for x in preds], axis=0)
        for preds in zip(*forecasts, strict=True)
    ]


def refit(fields, held, selected, mode):
    train = [g for g in fields if g.donor != held]
    queries = [(g.name, g.xy, g.x) for g in fields if g.donor == held]
    forecasts = []
    for index, step in selected:
        estimates = learn(train, queries, CONFIGS[index], mode, checks=(step,))
        forecasts.append(estimates[step])
    return forecasts


def outer(fields, held, solutions):
    train = [g for g in fields if g.donor != held]
    test = [g for g in fields if g.donor == held]
    queries = [(g.name, g.xy, g.x) for g in test]
    old = baseline(train, queries)
    rows = []
    for i, g in enumerate(test):
        estimates = {
            name: np.mean([x[i] for x in runs], axis=0)
            for name, runs in solutions.items()
        }
        estimates.update(
            single=solutions["graph"][0][i],
            original=old[i],
            blend=0.5 * (ranks(estimates["graph"]) + ranks(old[i])),
        )
        block = tile.tiles(g.xy)
        for method, pred in estimates.items():
            for j, target in enumerate(panel):
                rho = tile.score(pred[:, j], g.y[:, j], None)
                local = tile.score(pred[:, j], g.y[:, j], block)
                rows.append((held, g.name, method, target, rho, local))
    return rows


def tables(rows):
    df = pd.DataFrame(
        rows, columns=["held", "field", "method", "marker", "rho", "within_tile"]
    )
    by = df.groupby(["held", "method", "marker"])[["rho", "within_tile"]].mean()
    targets = by.groupby(["method", "marker"]).mean()
    return {
        "donors": by.reset_index(),
        "targets": targets.reset_index(),
        "medians": by.groupby(["held", "method"]).median().reset_index(),
        "summary": targets.groupby("method").median().reset_index(),
    }


def init(data):
    global FIELDS
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    FIELDS = next(f for name, f, _ in base.studies(data) if name == "rna_to_protein")


def evaluate(args):
    donor, i = args
    return source_task([g for g in FIELDS if g.donor != donor], i)


def apply(args):
    return refit(FIELDS, *args)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/night/graph"))
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    init(args.data)
    donors = sorted({g.donor for g in FIELDS})
    tasks = list(itertools.product(donors, range(len(CONFIGS))))
    with ProcessPoolExecutor(
        max_workers=args.jobs, initializer=init, initargs=(args.data,)
    ) as pool:
        records = []
        for j, ((held, i), group) in enumerate(
            zip(tasks, pool.map(evaluate, tasks), strict=True), start=1
        ):
            records.extend([[held, *row] for row in group])
            pd.DataFrame(
                records, columns=["held", "config", *KEYS, "step", "inner", *panel]
            ).to_csv(args.out / "grid.partial", index=False, float_format="%.8f")
            print(f"Completed inner configuration {j}/{len(tasks)}", flush=True)
        grid = pd.DataFrame(
            records, columns=["held", "config", *KEYS, "step", "inner", *panel]
        )
        chosen = pd.concat([choose(grid[grid.held == donor]) for donor in donors])
        for name, data in (("grid", grid), ("choices", chosen)):
            data.to_csv(args.out / (name + ".csv"), index=False, float_format="%.8f")
        (args.out / "grid.partial").unlink(missing_ok=True)
        finals = []
        for donor in donors:
            keep = chosen[chosen.held == donor]
            pairs = list(zip(keep.config, keep.step, strict=True))
            finals.extend([(donor, pairs, m) for m in ("graph", "cell", "shuffled")])
        predictions = {d: {} for d in donors}
        for (donor, _, mode), result in zip(
            finals, pool.map(apply, finals), strict=True
        ):
            predictions[donor][mode] = result
            print("Refitted", donor, mode, flush=True)
    scores = tables([r for d in donors for r in outer(FIELDS, d, predictions[d])])
    for key, table in scores.items():
        table.to_csv(args.out / (key + ".csv"), index=False, float_format="%.8f")
    print(scores["summary"])


if __name__ == "__main__":
    main()
