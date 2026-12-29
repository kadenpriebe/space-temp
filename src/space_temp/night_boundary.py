"""Select sites that resolve close predicted rankings in a known target area."""

import argparse
import tarfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from . import calibration, download, sampling, sweep_links
from . import night_learn as base
from .links import rna
from .transfer import ranks

TESTS = {"original": (13001, 32), "fresh": (120000003, 256)}
POLICIES = ("feedback", "fixed", "shuffled", "target", "coverage", "mixed", "random")
TARGETED = POLICIES[:4]


def groups(pred, bins=10):
    """Orthonormal rows per marker project onto groups of close forecasts."""
    n, markers = pred.shape
    if n < bins or bins < 1 or not np.isfinite(pred).all():
        raise ValueError("Need enough finite predictions to make groups")
    result = np.zeros((markers * bins, n), dtype=float)
    for i, order in enumerate(np.argsort(pred, axis=0, kind="stable").T):
        for j, indices in enumerate(np.array_split(order, bins)):
            result[i * bins + j, indices] = 1 / np.sqrt(len(indices))
    return result


def variance(k, cross, idx, pred=None):
    """Expected reduction in within-group variation, averaged over markers."""
    coeff = np.linalg.solve(base.gram(k, idx), k[idx])
    left = cross - cross[:, idx] @ coeff
    den = np.diag(k) + sampling.NOISE - np.einsum("ij,ij->j", k[idx], coeff)
    if np.min(den) <= 0:
        raise ValueError("Invalid posterior variance")
    numerator = np.einsum("ij,ij->j", left, left)
    if pred is not None:
        explained = groups(pred) @ left
        numerator -= np.einsum("ij,ij->j", explained, explained) / pred.shape[1]
    scores = np.maximum(0, numerator) / den
    scores[idx] = -np.inf
    return scores


def choose(replay, policy, acquired, rng):
    if policy not in POLICIES:
        raise ValueError(policy)
    if policy in ("coverage", "mixed"):
        return sampling.choose(
            replay.kernel[base.COVER[policy]], None, acquired, "coverage"
        )
    if policy == "random":
        return len(acquired)
    idx = np.array(list(acquired))
    k = replay.kernel[2]
    cross = replay.cross[1]
    if policy == "fixed":
        pred = replay.query
    elif policy == "target":
        pred = None
    else:
        difference = ranks(np.stack(list(acquired.values()))) - ranks(replay.prior[idx])
        if policy == "shuffled":
            difference = difference[rng.permutation(len(idx))]
        pred = replay.query + 0.5 * cross[:, idx] @ np.linalg.solve(
            base.gram(k, idx), difference
        )
    return int(np.argmax(variance(k, cross, idx, pred)))


def plan(replay, policy, read, seed, chooser=choose):
    """Only a budget-limited callback can reveal a site's measured protein values."""
    if policy not in POLICIES or len(replay.prior) < 15:
        raise ValueError("Invalid policy or pool")
    rng = np.random.default_rng([seed, 91441])
    acquired = {i: read(i) for i in range(sampling.START)}
    outputs = []
    while True:
        if len(acquired) in base.SITES:
            idx = np.array(list(acquired))
            observed = np.stack(list(acquired.values()))
            for name, pred in base.corrections(replay, idx, observed):
                if name == "mixed" or policy == "coverage":
                    outputs.append((policy, name, len(idx), pred))
        if len(acquired) == 15:
            return outputs, tuple(acquired)
        j = chooser(replay, policy, acquired, rng)
        if j in acquired:
            raise ValueError("Site measured twice")
        acquired[j] = read(j)


def task(job, tests=TESTS, prepare=None):
    block, phase, mask, start, stop = job
    field = block.field
    rows, overlap = [], []
    for repeat in range(start, stop):
        seed = tests[phase][0] + repeat
        pool, test = sampling.splits(field.xy, seed, region=mask == "region")
        replay = base.build(block.maps, block.reference, pool, test)
        predictions = [("reference", "zero", 0, replay.query)]
        chooser = choose if prepare is None else prepare(block.maps, pool, test, seed)
        sites = {}
        for policy in POLICIES:
            forecast, chosen = plan(
                replay, policy, lambda i, p=pool: field.y[p[i]], seed, chooser
            )
            predictions.extend(forecast)
            sites[policy] = set(chosen[sampling.START :])
        # Complete every acquisition and forecast before resolving any scoring label.
        truth = field.y[test]
        key = (phase, mask, repeat, field.donor, field.name)
        for policy, model, n, pred in predictions:
            rows.append((*key, policy, model, n, sampling.rho(truth, pred).mean()))
        for policy, subset in sites.items():
            overlap.append((*key, policy, len(subset & sites["feedback"])))
    return rows, overlap


def compare(rows, overlap, tests=TESTS):
    index = ["phase", "mask", "repeat", "donor", "field"]
    df = pd.DataFrame(rows, columns=[*index, "policy", "model", "sites", "rho"])
    keys = ["phase", "mask", "policy", "model", "sites"]
    individual = df.groupby(keys + ["repeat", "donor"]).rho.mean()
    donors = individual.groupby(keys + ["donor"]).mean().reset_index()
    avg = individual.groupby(keys).mean().reset_index()
    final = (
        individual.groupby(keys + ["repeat"])
        .mean()
        .xs(15, level="sites")
        .unstack(["policy", "model"])
    )
    contrasts = []
    for (phase, mask), scores in final.groupby(["phase", "mask"]):
        for a, b, model in [
            *(("feedback", p, "mixed") for p in POLICIES[1:]),
            ("feedback", "coverage", "original"),
            ("target", "mixed", "mixed"),
        ]:
            delta = scores[a, "mixed"] - scores[b, model]
            if len(delta) != tests[phase][1] or not np.isfinite(delta).all():
                raise ValueError("Missing paired results")
            contrasts.append(
                [
                    phase,
                    mask,
                    a,
                    b,
                    model,
                    len(delta),
                    delta.mean(),
                    (delta > 0).sum(),
                    delta.quantile(0.1),
                    delta.quantile(0.9),
                ]
            )
    paired = pd.DataFrame(
        contrasts,
        columns=[
            "phase",
            "mask",
            "policy",
            "against",
            "model",
            "masks",
            "gain",
            "wins",
            "p10",
            "p90",
        ],
    )
    common = pd.DataFrame(overlap, columns=[*index, "policy", "shared"])
    keep = ["phase", "mask", "policy"]
    shared = (
        common.groupby(keep + ["donor"])
        .shared.mean()
        .groupby(keep)
        .mean()
        .reset_index()
    )
    return {"summary": avg, "donors": donors, "paired": paired, "shared": shared}


def decide(paired):
    test = paired[paired.policy.eq("feedback")]
    main = test[test.against.eq("coverage")]
    fresh = main[main.phase.eq("fresh")]
    original = main[main.phase.eq("original")]
    effects = test[test.against.isin(["fixed", "shuffled", "target"])]
    if len(fresh) != 4 or len(original) != 4 or len(effects) != 12:
        raise ValueError("Missing contrasts")
    return pd.DataFrame(
        [
            {
                "original_goal": bool(
                    (original.gain >= 0.010).all() and (fresh.gain > 0).all()
                ),
                "feedback_effect": bool((effects.gain >= 0.002).all()),
            }
        ]
    )


def check(summary, ref):
    """Shared comparisons should reproduce on every original mask type."""
    keys = ["mask", "policy", "model", "sites"]

    def take(x):
        return (
            x[
                x.phase.eq("original")
                & x.policy.isin(["reference", "coverage", "mixed", "random"])
            ]
            .set_index(keys)
            .rho.sort_index()
        )

    a = take(summary)
    b = take(ref).reindex(a.index)
    if len(a) != 26 or not np.allclose(a, b, rtol=0, atol=5.1e-9):
        raise ValueError("Failed to reproduce earlier shared comparisons")


def run(data, jobs, tests=TESTS, prepare=None):
    worker = partial(task, tests=tests, prepare=prepare)
    path = data / "stonsil.tar"
    download.verify_file(path, download.manifest()[path.name])
    with tarfile.open(data / "stonsil.tar") as archive:
        fields = [
            sweep_links.Field(name, "D" if name == "D1" else "A+B", *rna(archive, name))
            for name in ("A1", "B1", "D1")
        ]
    rows = []
    overlap = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for donor in ("A+B", "D"):
            train = [f for f in fields if f.donor != donor]
            test = [f for f in fields if f.donor == donor]
            priors = calibration.prior_for_donor(train, [(f.xy, f.x) for f in test])
            for f, prior in zip(test, priors, strict=True):
                block = base.Block(f, sampling.features(f.xy, f.x), prior)
                for phase, (_, n) in tests.items():
                    work = [
                        (block, phase, mask, k, min(k + 8, n))
                        for mask in base.MASKS
                        for k in range(0, n, 8)
                    ]
                    for i, (results, counts) in enumerate(pool.map(worker, work), 1):
                        rows.extend(results)
                        overlap.extend(counts)
                        if i % 8 == 0:
                            print(f.name, phase, i, len(work), flush=True)
    tables = compare(rows, overlap, tests)
    check(tables["summary"], pd.read_csv("results/night/learn/summary.csv"))
    tables["decision"] = decide(tables["paired"])
    return tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/night/boundary"))
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    output = run(args.data, args.jobs)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, frame in output.items():
        frame.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    print(output["decision"])


if __name__ == "__main__":
    main()
