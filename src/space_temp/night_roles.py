"""Learn protein ranks and percentile thresholds from both roles of each pair."""

import argparse
import itertools
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from torch import nn

from . import night_align as graph
from . import night_balance as prior
from . import night_split as probes
from . import sweep_links as base
from .links import genes
from .transfer import panel, ranks

WIDTHS = {"compact": (0.7, 1.5, 3.0), "wide": (0.8, 2.0, 5.5)}
CONFIGS = tuple(itertools.product(WIDTHS, (False, True)))
STEPS = (100, 300, 700, 1400)
SEEDS = (417, 853, 1193)
MODES = ("roles", "copy", "random", "rank_only")
BATCH = 192


@dataclass(frozen=True)
class Labeled:
    field: base.Field
    pairs: np.ndarray


def query(f):
    return prior.Query(f.name, f.xy, f.x)


def blocks(train):
    if len(train) > 1:
        return train
    entry = train[0]
    f = entry.field
    # Reuse the original quadrant assignments and the same indices for both roles.
    index = base.Field(f.name, f.donor, f.xy, np.arange(len(f.x)), f.y)
    return [
        Labeled(base.Field(b.name, b.donor, b.xy, f.x[b.x], b.y), entry.pairs[b.x])
        for b in base.inner_fields([index])
    ]


def features(q, spec):
    """Build within-map features without depth, abundance or absolute coordinates."""
    if not isinstance(q, prior.Query) or q.x.shape != (len(q.xy), len(genes)):
        raise ValueError("Expected the 22 RNA proportions only")
    name, indicator = spec
    x = q.x
    log = np.log1p(x / np.maximum(x.mean(axis=0), 1e-12))
    parts = [ranks(x), log]
    if indicator:
        parts.append(x > 0)
    local = np.column_stack(parts)
    views = [local]
    n = len(local)
    distances, idx = cKDTree(q.xy).query(q.xy, k=min(n, 161), workers=1)
    if n < 2 or (distances[:, 1] <= 0).any():
        raise ValueError("Distinct tissue locations required")
    distances = distances[:, 1:] / np.median(distances[:, 1])
    ix = idx[:, 1:]
    for width in WIDTHS[name]:
        logw = -0.5 * (distances / width) ** 2
        w = np.exp(logw - logw.max(axis=1, keepdims=True))
        w /= w.sum(axis=1, keepdims=True)
        op = csr_matrix(
            (w.ravel(), ix.ravel(), np.arange(n + 1) * ix.shape[1]), shape=(n, n)
        )
        views.append(op @ local)
    z = base.standardize(np.column_stack(views)) * np.sqrt(12)
    return torch.as_tensor(z, dtype=torch.float32)


def randomized(pairs, seed):
    """Redistribute directed totals conditional on all site-level unordered totals."""
    rng = np.random.default_rng(seed)
    out = pairs.copy()
    for i, j in itertools.combinations(range(pairs.shape[1]), 2):
        total = pairs[:, i, j] + pairs[:, j, i]
        group = rng.multivariate_hypergeometric(
            total, int(pairs[:, i, j].sum()), method="marginals"
        )
        out[:, i, j] = group
        out[:, j, i] = total - group
    if not np.array_equal(pairs.sum(axis=0), out.sum(axis=0)) or not np.array_equal(
        pairs + pairs.swapaxes(1, 2), out + out.swapaxes(1, 2)
    ):
        raise ValueError("Randomization changed a constrained total")
    return out


def targets(source, mode, seed):
    t = randomized(source.pairs, seed) if mode == "random" else source.pairs
    y, left, right = probes.fractions(t)
    if not np.array_equal(y, source.field.y):
        raise ValueError("Original abundance target changed")
    if mode == "copy":
        left = right = y
    z = ranks(np.stack([y, left, right], axis=1))
    thresholds = z[..., None] > (np.arange(1, 8) / 8 - 0.5)
    return torch.as_tensor(
        np.concatenate([z[..., None] * np.sqrt(12), thresholds], axis=3),
        dtype=torch.float32,
    )


def minibatches(lengths, steps, seed):
    """Every block has equal probability for every draw in each batch."""
    rng = np.random.default_rng(seed)
    group = rng.integers(len(lengths), size=(steps, BATCH))
    offset = np.r_[0, np.cumsum(lengths)[:-1]]
    ids = offset[group] + (rng.random(group.shape) * np.asarray(lengths)[group]).astype(
        int
    )
    return torch.from_numpy(ids)


def network(width):
    return nn.Sequential(
        nn.Linear(width, 64),
        nn.SiLU(),
        nn.Dropout(0.15),
        nn.Linear(64, 64),
        nn.SiLU(),
        nn.Dropout(0.15),
        nn.Linear(64, 3 * len(panel) * 8),
        nn.Unflatten(1, (3, len(panel), 8)),
    )


def loss(pred, truth, ordinal):
    value = (pred[..., 0] - truth[..., 0]).square()
    if ordinal:
        ce = nn.functional.binary_cross_entropy_with_logits(
            pred[..., 1:], truth[..., 1:], reduction="none"
        ).mean(dim=-1)
        value = (value + ce) / 2
    per_role = value.mean(dim=(0, 2))
    return (per_role[0] + per_role.sum()) / 4


def predict(net, x, ordinal):
    """Return rank sums in half-rank units so that tied votes stay tied."""
    with torch.inference_mode():
        output = net(x)
        rank = rankdata(output[..., 0].numpy(), axis=0)
        if ordinal:
            exceed = output[..., 1:].sigmoid().mean(dim=-1).numpy()
            rank = rank + rankdata(exceed, axis=0)
    return rank


def learn(train, queries, spec, mode="roles", checks=STEPS, seeds=SEEDS):
    if (
        not train
        or not queries
        or len({t.field.donor for t in train}) != 1
        or not all(type(q) is prior.Query for q in queries)
    ):
        raise ValueError("Need one training donor and unlabeled queries")
    if {t.field.name for t in train} & {q.name for q in queries}:
        raise ValueError("Overlapping fit and test blocks")
    if mode not in MODES:
        raise ValueError("Unknown training mode")
    lengths = [len(t.field.x) for t in train]
    x = torch.cat([features(query(t.field), spec) for t in train])
    observed = [features(q, spec) for q in queries]
    ordinal = mode != "rank_only"
    votes = {
        step: [np.zeros((len(q.x), 3, len(panel))) for q in queries] for step in checks
    }
    for seed in seeds:
        torch.manual_seed(seed)
        y = torch.cat([targets(t, mode, [seed, i]) for i, t in enumerate(train)])
        net = network(x.shape[1])
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.03)
        batches = minibatches(lengths, max(checks), seed)
        for step, idx in enumerate(batches, 1):
            optimizer.zero_grad(set_to_none=True)
            pred = net(x.index_select(0, idx))
            objective = loss(pred, y.index_select(0, idx), ordinal)
            objective.backward()
            optimizer.step()
            if step in votes:
                net.eval()
                for output, test in zip(votes[step], observed, strict=True):
                    output += predict(net, test, ordinal)
                net.train()
    # Integer multiples of a half-rank. All models in each vote share a divisor.
    if not all(np.isfinite(x).all() for group in votes.values() for x in group):
        raise ValueError("Invalid predicted ranks")
    return votes


def choose(grid):
    order = grid.sort_values(["inner", "step", "config"], ascending=[False, True, True])
    distinct = order.drop_duplicates("config")
    return distinct.sort_values(["inner", "config"], ascending=[False, True]).head(3)


def validate(train, held):
    inner = blocks(train)
    grid = []
    validation = []
    for config, spec in enumerate(CONFIGS):
        results = {step: [] for step in STEPS}
        for k, block in enumerate(inner):
            values = learn(inner[:k] + inner[k + 1 :], [query(block.field)], spec)
            target = ranks(block.field.y)
            for step, (estimate,) in values.items():
                pred = estimate[:, 0]
                rho = base.spearman(pred, target)
                results[step].append(rho)
                validation.append(
                    (
                        held,
                        config,
                        block.field.name,
                        step,
                        prior.fingerprint(pred),
                        *rho,
                    )
                )
            print(
                f"{held}: validated config {config} on {block.field.name}", flush=True
            )
        for step, values in results.items():
            rho = np.mean(values, axis=0)
            grid.append((held, config, *spec, step, np.median(rho), *rho))
    scores = pd.DataFrame(
        grid, columns=["held", "config", "width", "indicator", "step", "inner", *panel]
    )
    records = pd.DataFrame(
        validation, columns=["held", "config", "block", "step", "sha256", *panel]
    )
    return scores, records, choose(scores)


def forecast(sections, held):
    train = [Labeled(s.field, s.pairs) for s in sections if s.field.donor != held]
    queries = [query(s.field) for s in sections if s.field.donor == held]
    if (
        not queries
        or len({s.field.donor for s in train}) != 1
        or len({s.field.name for s in sections}) != len(sections)
    ):
        raise ValueError("Expected both donors with distinct images")
    grid, validation, choices = validate(train, held)
    reference = prior.original([t.field for t in train], queries)
    maps = {q.name: {"original": v} for q, v in zip(queries, reference, strict=True)}
    directions = {q.name: {} for q in queries}
    for mode in MODES:
        total = [np.zeros((len(q.x), 3, len(panel))) for q in queries]
        for row in choices.itertuples():
            selected = learn(train, queries, CONFIGS[row.config], mode, (row.step,))[
                row.step
            ]
            for z, part in zip(total, selected, strict=True):
                z += part
        for q, z in zip(queries, total, strict=True):
            predictions = maps[q.name]
            predictions["net_" + mode] = z[:, 0]
            predictions[mode] = rankdata(z[:, 0], axis=0) + rankdata(
                predictions["original"], axis=0
            )
            if mode in ("roles", "random"):
                directions[q.name][mode] = z[:, 1:]
        print(f"{held}: refit {mode}", flush=True)
    return grid, validation, choices, maps, directions


def adjust(x, y, abundance, depth):
    """Partial correlation for asymmetric role ranks, used for scoring only."""
    ordered = ranks(abundance)
    controls = np.column_stack([np.ones(len(x)), ranks(depth)])
    out = []
    for j in range(len(panel)):
        z = np.column_stack([x[:, j], y[:, j]])
        design = np.column_stack([controls, ordered[:, j]])
        residual = z - design @ np.linalg.lstsq(design, z, rcond=None)[0]
        out.append(graph.correlate(residual[:, 0], residual[:, 1]))
    return np.array(out)


def direction_scores(section, estimates):
    f = section.field
    values, left, right = probes.fractions(section.pairs)
    truth = ranks(left) - ranks(right)
    depth = section.pairs.sum(axis=(1, 2))
    items = []
    for mode, estimate in estimates.items():
        pred = ranks(estimate[:, 0]) - ranks(estimate[:, 1])
        partial = adjust(pred, truth, values, depth)
        raw = graph.correlate(pred, truth)
        for marker, v, u in zip(panel, partial, raw, strict=True):
            items.append((f.donor, f.name, mode, marker, v, u))
    return items


def directions(rows):
    fields = pd.DataFrame(
        rows, columns=["held", "field", "method", "marker", "adjusted", "raw"]
    )
    donors = fields.groupby(["held", "method", "marker"])[["adjusted", "raw"]].mean()
    medians = donors.groupby(["held", "method"]).median().reset_index()
    markers = donors.groupby(["method", "marker"]).mean()
    summary = markers.groupby("method").median()
    contrasts = []
    for donor, group in medians.groupby("held"):
        scores = group.set_index("method").adjusted
        gap = scores.roles - scores.random
        contrasts.append(
            (
                donor,
                scores.roles,
                scores.random,
                gap,
                bool(scores.roles >= 0.10 and gap >= 0.05),
            )
        )
    return {
        "role_fields": fields,
        "role_donors": donors.reset_index(),
        "role_medians": medians,
        "role_markers": markers.reset_index(),
        "role_summary": summary.reset_index(),
        "role_decisions": pd.DataFrame(
            contrasts, columns=["held", "roles", "random", "gap", "passed"]
        ),
    }


def decisions(summary):
    for key, expected in prior.REFERENCE.items():
        value = summary.loc["original", key]
        if not np.isfinite(value) or abs(value - expected) > 5.01e-9:
            raise ValueError(f"Original score changed on {key}")
    checks = []
    for claim, method in [
        ("goal", "original"),
        ("roles", "copy"),
        ("roles", "random"),
        ("thresholds", "rank_only"),
        ("detail", "original"),
    ]:
        gain = summary.loc["roles"] - summary.loc[method]
        if claim == "detail":
            passed = (
                gain.detail >= 0.010 and gain["detail_A+B"] > 0 and gain.detail_D > 0
            )
        else:
            margin = (
                summary.loc["roles", "overall"] >= prior.THRESHOLD
                if claim == "goal"
                else gain.overall >= 0.005
            )
            passed = margin and gain["A+B"] > 0 and gain["D"] > 0
        checks.append(
            dict(test=claim, against=method, **gain.to_dict(), passed=bool(passed))
        )
    return pd.DataFrame(checks)


def summarize(rows):
    fields = pd.DataFrame(rows)
    cols = ["rho", "smooth", "detail", "within_tile", "random_detail"]
    if not np.isfinite(fields[cols]).all().all():
        raise ValueError("Incomplete benchmark")
    donors = fields.groupby(["held", "method", "marker"])[cols].mean()
    markers = donors.groupby(["method", "marker"]).mean()
    medians = donors.groupby(["held", "method"]).median()
    summary = markers.groupby("method").median().rename(columns={"rho": "overall"})
    summary["average"] = markers.rho.groupby("method").mean()
    for held in ("A+B", "D"):
        summary[held] = medians.loc[held, "rho"]
        summary[f"detail_{held}"] = medians.loc[held, "detail"]
    return {
        "fields": fields,
        "donors": donors.reset_index(),
        "medians": medians.reset_index(),
        "markers": markers.reset_index(),
        "summary": summary.reset_index(),
        "decisions": decisions(summary),
    }


def audit(sections):
    """Check that every shuffled training target preserves the required marginals."""
    records = []
    shifts = []
    for held in ("D", "A+B"):
        train = [s for s in sections if s.field.donor != held]
        for seed in SEEDS:
            for i, s in enumerate(train):
                changed = randomized(s.pairs, [seed, i])
                target, left, right = probes.fractions(changed)
                if not np.array_equal(target, s.field.y):
                    raise ValueError("Changed primary target")
                n = s.pairs.sum()
                moved = np.abs(changed - s.pairs).sum() // 2
                records.append((held, s.field.name, seed, n, moved, moved / n))
                # Descriptive check only. How much did randomization alter the labels?
                _, a, b = probes.fractions(s.pairs)
                before = ranks(a) - ranks(b)
                after = ranks(left) - ranks(right)
                metrics = [
                    graph.correlate(ranks(a), ranks(left)),
                    graph.correlate(ranks(b), ranks(right)),
                    graph.correlate(before, after),
                    adjust(before, after, target, s.pairs.sum(axis=(1, 2))),
                ]
                shifts.extend(
                    (held, s.field.name, seed, marker, *values)
                    for marker, *values in zip(panel, *metrics, strict=True)
                )
    return {
        "orientation": pd.DataFrame(
            records,
            columns=["held", "training", "seed", "pairs", "reassigned", "fraction"],
        ),
        "role_perturbation": pd.DataFrame(
            shifts,
            columns=[
                "held",
                "training",
                "seed",
                "marker",
                "first",
                "second",
                "difference",
                "adjusted",
            ],
        ),
    }


def run(sections, cache):
    grids, validation, chosen, hashes = [], [], [], []
    predictions, roles = {}, {}
    for held in ("D", "A+B"):
        grid, inner, picks, maps, orientations = forecast(sections, held)
        grids.append(grid)
        validation.append(inner)
        chosen.append(picks)
        predictions.update(maps)
        roles.update(orientations)
        for name, table in maps.items():
            for key, values in table.items():
                hashes.append((held, name, key, "sum", prior.fingerprint(values)))
            for mode, arms in orientations[name].items():
                for j, role in enumerate(["first", "second"]):
                    hashes.append(
                        (held, name, mode, role, prior.fingerprint(arms[:, j]))
                    )
    rows, diagnostics = [], []
    for s in sections:
        f = s.field
        scores, _ = graph.diagnose(f, predictions[f.name], cache)
        rows.extend(scores)
        diagnostics.extend(direction_scores(s, roles[f.name]))
    return {
        "grid": pd.concat(grids, ignore_index=True),
        "validation": pd.concat(validation, ignore_index=True),
        "choices": pd.concat(chosen, ignore_index=True),
        "predictions": pd.DataFrame(
            hashes, columns=["held", "field", "method", "target", "sha256"]
        ),
        **audit(sections),
        **summarize(rows),
        **directions(diagnostics),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/night/roles"))
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory(prefix="night-roles-") as tmp:
        results = run(probes.load(args.data), Path(tmp))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in results.items():
        table.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    for name in ("summary", "decisions", "role_decisions"):
        print(results[name].to_string(index=False))


if __name__ == "__main__":
    main()
