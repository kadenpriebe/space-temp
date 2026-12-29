"""Pair two supervised RNA panel widths under alternative count-noise models."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_breadth as breadth
from . import night_panel as design
from . import night_rna as nr
from .transfer import panel, ranks

SCHEMES = ("binomial", "poisson", "fixed_total", "poisson_alt_cap")
WIDTHS = (22, 128)
BUDGETS = (32, 128)
DRAWS = 12


def allocate(x, n, rng):
    """Conditional multinomial counts with empirical proportions."""
    totals = x.sum(axis=1)
    if np.any((n > 0) & (totals == 0)):
        raise ValueError("Cannot allocate to an empty profile")
    return rng.multinomial(n, x / np.maximum(totals[:, None], 1))


def pair(x, cap, budget, scheme, rng):
    """Return small and large count panels, plus the common per-spot expectation."""
    narrow = x[:, : WIDTHS[0]]
    n = narrow.sum(axis=1)
    target = np.minimum(n if scheme == "poisson_alt_cap" else cap, budget)
    if np.any(target > n):
        raise ValueError("Unattainable count cap")
    if scheme == "binomial":
        q = target / np.maximum(x.sum(axis=1), 1)
        p = target / np.maximum(n, 1)
        wide = rng.binomial(x, q[:, None])
        # Keep the shared successes, then sample the remaining counts to reach p.
        shared = wide[:, : WIDTHS[0]]
        extra = np.divide(p - q, 1 - q, out=np.zeros_like(p), where=q < 1)
        small = shared + rng.binomial(narrow - shared, extra[:, None])
    elif scheme in SCHEMES:
        total = target if scheme == "fixed_total" else rng.poisson(target)
        wide = allocate(x, total, rng)
        shared = wide[:, : WIDTHS[0]]
        small = shared + allocate(narrow, total - shared.sum(axis=1), rng)
    else:
        raise ValueError("Unknown noise model")
    return small, wide, target


def diagnostics(x, sample, target, scheme):
    """Compare realized total-count errors to the conditional variance."""
    if scheme == "fixed_total":
        variance = np.zeros_like(target)
    elif scheme == "binomial":
        variance = target * (1 - target / np.maximum(x.sum(axis=1), 1))
    else:
        variance = target
    error = sample.sum(axis=1) - target
    return variance.mean(), np.mean(error**2), np.mean(np.any(sample > x, axis=1))


def run(fields):
    records, checks = [], []
    for fold, held in enumerate(sorted({f.donor for f in fields})):
        train = [f for f in fields if f.donor != held]
        orders = breadth.gene_orders(train)
        test = [f for f in fields if f.donor == held]
        x = [f.counts[:, orders["supervised"]].toarray() for f in train + test]
        caps = [
            breadth.count_cap((a, f.counts[:, orders["spatial"][:8]].toarray()))
            for a, f in zip(x, train + test, strict=True)
        ]
        pools = [design.Map(replace(f, y=None)).pools for f in train + test]
        y = [ranks(f.y) for f in train]
        m = len(train)
        for budget in BUDGETS:
            for scheme_id, scheme in enumerate(SCHEMES):
                for draw in range(1, DRAWS + 1):
                    paired = []
                    for i, (a, cap) in enumerate(zip(x, caps, strict=True)):
                        seed = [17879, fold, budget, scheme_id, draw, i]
                        paired.append(
                            pair(a, cap, budget, scheme, np.random.default_rng(seed))
                        )
                    small, wide, expected = zip(*paired, strict=True)
                    for k, counts in zip(WIDTHS, (small, wide), strict=True):
                        matrices = [
                            breadth.features(a, ops)
                            for a, ops in zip(counts, pools, strict=True)
                        ]
                        pred = design.predict(matrices[:m], y, matrices[m:])
                        key = ("supervised", k, budget, scheme)
                        records.extend(
                            breadth.observations(
                                test, counts[m:], pred, key, draw, expected[m:]
                            )
                        )
                        for a, s, target in zip(
                            x[m:], counts[m:], expected[m:], strict=True
                        ):
                            checks.append(
                                (*key, held, *diagnostics(a[:, :k], s, target, scheme))
                            )
                print("Finished", held, budget, scheme, flush=True)
    scores = pd.DataFrame(
        records,
        columns=[
            *breadth.KEYS,
            "held_out",
            "image",
            "draw",
            "expected",
            "retained",
            "nonzero",
            *panel,
        ],
    )
    control = pd.DataFrame(
        checks,
        columns=[
            *breadth.KEYS,
            "held_out",
            "variance",
            "squared_error",
            "fraction_exceeding",
        ],
    )
    tables = breadth.summarize(scores)
    tables["noise"] = control.groupby([*breadth.KEYS, "held_out"]).mean()
    return tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/night/noise"))
    args = p.parse_args()
    fields, _ = nr.load(args.data)
    tables = run(fields)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.out / (name + ".csv"), float_format="%.8f")
    print(tables["summary"].round(5).to_string())


if __name__ == "__main__":
    main()
