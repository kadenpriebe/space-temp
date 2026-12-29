"""Does the correction rely on assigning each protein panel to its actual site?"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import calibration, sampling
from . import sweep_links as links
from .transfer import ranks


def select(design):
    """Plan a batch without any protein observations."""
    dxy, kernel, _ = design
    chosen = dict.fromkeys(range(sampling.START))
    for _ in range(sampling.BUDGETS[-1]):
        chosen[sampling.choose(kernel, dxy, chosen, "coverage")] = None
    return np.array(list(chosen))


def predictions(design, idx, measured, reference, query, order):
    """Keep the test outcomes out of prediction, even for negative controls."""
    _, kernel, cross = design
    gram = kernel[np.ix_(idx, idx)] + sampling.NOISE * np.eye(len(idx))
    projection = 0.25 * np.linalg.solve(gram, cross[:, idx].T).T
    y = ranks(measured)
    r = ranks(reference)
    residual = y - r
    yield "no_sites", query
    yield "paired", query + projection @ residual
    # Each permutation moves a complete panel, preserving correlations between targets.
    for p in order:
        yield "shuffle_panels", query + projection @ (y[p] - r)
        yield "shuffle_residuals", query + projection @ residual[p]


def challenge(field, prior, repeats, shuffles):
    maps = sampling.features(field.xy, field.x)
    for mask in ("scattered", "region"):
        for seed in range(repeats):
            pool, test = sampling.splits(field.xy, 13001 + seed, mask == "region")
            design = sampling.design(maps, pool, test)["profiles"]
            idx = select(design)
            sites = pool[idx]
            rand = np.random.default_rng(
                [104729, seed, int(mask == "region"), len(field.x)]
            )
            order = (rand.permutation(len(idx)) for _ in range(shuffles))
            for arm, pred in predictions(
                design, idx, field.y[sites], prior[sites], prior[test], order
            ):
                yield (
                    field.donor,
                    field.name,
                    mask,
                    seed,
                    arm,
                    sampling.rho(field.y[test], pred).mean(),
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs/search/site"))
    parser.add_argument("--repeats", type=int, default=32)
    parser.add_argument("--shuffles", type=int, default=32)
    args = parser.parse_args()
    if min(args.repeats, args.shuffles) < 1:
        parser.error("repeats and shuffles must both be positive")
    records = []
    for task, fields, _ in links.studies(args.data):
        if task != "rna_to_protein":
            continue
        for donor in sorted({f.donor for f in fields}):
            train = [f for f in fields if f.donor != donor]
            test = [f for f in fields if f.donor == donor]
            priors = calibration.prior_for_donor(train, [(f.xy, f.x) for f in test])
            for field, prior in zip(test, priors, strict=True):
                records.extend(challenge(field, prior, args.repeats, args.shuffles))
    df = pd.DataFrame(records, columns=["donor", "image", "mask", "seed", "arm", "rho"])
    keys = ["mask", "arm"]
    means = df.groupby(keys + ["donor", "image", "seed"]).rho.mean()
    donors = means.groupby(keys + ["donor"]).mean().reset_index()
    summary = donors.groupby(keys).rho.mean().reset_index()
    args.out.mkdir(parents=True, exist_ok=True)
    donors.to_csv(args.out / "donors.csv", index=False, float_format="%.8f")
    summary.to_csv(args.out / "summary.csv", index=False, float_format="%.8f")
    print(summary)


if __name__ == "__main__":
    main()
