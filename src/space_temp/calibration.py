"""Does measuring new locations add value beyond a prior fit on another donor?"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import sampling
from . import sweep_links as links
from .transfer import ranks

POLICIES = ("random", "spaced", "representative", "coverage", "adaptive", "residual")


def prior_for_donor(train, queries):
    """Query arguments contain positions and observed RNA only."""
    specs = links.plans(links.tune(train))["molecular_ensemble"]
    fit = links.encode(train)
    heads = [links.features(xy, x) for xy, x in queries]
    estimates = [links.predict(fit, heads, spec) for spec in specs]
    return [
        ranks(np.mean([ranks(p) for p in predictions], axis=0))
        for predictions in zip(*estimates, strict=True)
    ]


def augment(matrices, prior, pool, test, observe, policy):
    """Fit a residual to ranks restricted to sites acquired so far."""
    dxy, kernel, cross = matrices
    observations = {i: observe(i) for i in range(sampling.START)}
    for extra in range(sampling.BUDGETS[-1] + 1):
        idx = np.array(list(observations))
        if extra in sampling.BUDGETS:
            only = sampling.predict(kernel, cross, observations)
            correction = only - sampling.predict(
                kernel, cross, {i: prior[pool[i]] for i in idx}
            )
            for model, est in (
                ("measured_only", only),
                ("quarter_update", prior[test] + 0.25 * correction),
                ("full_update", prior[test] + correction),
            ):
                yield extra, model, est
        if extra == sampling.BUDGETS[-1]:
            break
        if policy == "residual":
            # Post hoc control. Weight the coverage gain toward sites similar
            # to those where observed ranks differed most from the reference.
            col = kernel[:, idx]
            coef = np.linalg.solve(col[idx] + sampling.NOISE * np.eye(len(idx)), col.T)
            post = kernel - col @ coef
            gain = np.sum(post**2, axis=0) / (sampling.NOISE + post.diagonal())
            difference = ranks(np.stack(list(observations.values()))) - ranks(
                prior[pool[idx]]
            )
            err = (difference**2).mean(axis=1)
            local = (col @ err) / np.maximum(col.sum(axis=1), 1e-12)
            score = gain * (0.2 + local / max(err.mean(), 1e-12))
            score[idx] = -np.inf
            choice = int(np.argmax(score))
        else:
            choice = sampling.choose(kernel, dxy, observations, policy)
        if choice in observations:
            raise RuntimeError("Repeated measurement")
        observations[choice] = observe(choice)


def challenge(field, prior, repeats):
    xy, x, y = field.xy, field.x, field.y
    maps = sampling.features(xy, x)
    for regime in ("scattered", "region"):
        for seed in range(repeats):
            pool, test = sampling.splits(xy, seed + 13001, region=regime == "region")
            matrices = sampling.design(maps, pool, test)["profiles"]
            yield [
                field.donor,
                field.name,
                regime,
                seed,
                "reference",
                "no_target_sites",
                0,
                sampling.rho(y[test], prior[test]).mean(),
            ]
            for policy in POLICIES:
                for extra, model, pred in augment(
                    matrices, prior, pool, test, lambda i, pool=pool: y[pool[i]], policy
                ):
                    yield [
                        field.donor,
                        field.name,
                        regime,
                        seed,
                        policy,
                        model,
                        extra + sampling.START,
                        sampling.rho(y[test], pred).mean(),
                    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/search/calibration"))
    p.add_argument("--repeats", type=int, default=32)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("repeats must be positive")
    args.out.mkdir(exist_ok=True, parents=True)
    records = []
    for task, fields, _ in links.studies(args.data):
        if task != "rna_to_protein":
            continue
        for held in sorted({f.donor for f in fields}):
            train = [f for f in fields if f.donor != held]
            test = [f for f in fields if f.donor == held]
            p0 = prior_for_donor(train, [(f.xy, f.x) for f in test])
            for field, prior in zip(test, p0, strict=True):
                records.extend(challenge(field, prior, args.repeats))
                print("Scored", field.name, flush=True)
    df = pd.DataFrame(
        records,
        columns=["donor", "image", "mask", "repeat", "policy", "model", "total", "rho"],
    )
    idx = ["mask", "policy", "model", "total"]
    # Every image has the same number of repeats.
    donors = df.groupby(idx + ["donor"]).rho.mean().reset_index()
    totals = donors.groupby(idx).rho.mean().reset_index()
    donors.to_csv(args.out / "donors.csv", index=False, float_format="%.8f")
    totals.to_csv(args.out / "summary.csv", index=False, float_format="%.8f")
    print(
        totals.query("total==0 or total==15")
        .pivot(index=["policy", "model"], columns="mask", values="rho")
        .round(5)
    )


if __name__ == "__main__":
    main()
