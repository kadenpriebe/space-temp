"""Test whether feedback can learn the structure of errors in another donor's map."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import softmax

from . import calibration, sampling
from . import sweep_links as links
from .transfer import ranks

BUDGETS = (5, 6, 10, 15, 30, 60)
POLICIES = ("coverage", "equal", "feedback", "shuffled")
SEEDS = {"original": 13001, "fresh": 780001}


def kernels(maps, reference, pool, test):
    """Only positions, visible RNA and frozen predictions enter these kernels."""
    base = sampling.design(maps, pool, test)
    p = reference[pool]
    dist = cdist(p, p, "sqeuclidean")
    scale = max(np.median(dist), 1e-12)
    inside = np.stack([base["profiles"][1], base["xy"][1], np.exp(-dist / scale)])
    cross = np.stack(
        [
            base["profiles"][2],
            base["xy"][2],
            np.exp(-cdist(reference[test], p, "sqeuclidean") / scale),
        ]
    )
    return inside, cross


def update_variance(posterior, i):
    """Rank-one conditional covariance update, one stack entry per kernel."""
    col = posterior[:, :, i].copy()
    scale = np.maximum(col[:, i], 0) + sampling.NOISE
    posterior -= col[:, :, None] * (col / scale[:, None])[:, None, :]


def gains(posterior):
    variance = posterior.diagonal(axis1=1, axis2=2)
    return np.einsum("kij,kij->kj", posterior, posterior) / (
        np.maximum(0, variance) + sampling.NOISE
    )


def fit(k, idx, difference):
    """Working likelihood for each marker and kernel. Solve only on purchased spots."""
    gram = k[:, idx, :][:, :, idx] + sampling.NOISE * np.eye(len(idx))
    coef = np.linalg.solve(
        gram, np.broadcast_to(difference, (len(k), *difference.shape))
    )
    sign, logdet = np.linalg.slogdet(gram)
    if (sign <= 0).any():
        raise ValueError("Covariance must be positive definite")
    logp = -0.5 * (logdet[:, None] + np.einsum("ktp,tp->kp", coef, difference) / 0.04)
    return softmax(logp, axis=0), coef


def predictions(k, cross, prior, query, observe, policy, seed=7, budgets=BUDGETS):
    """Query only selected values. The challenge evaluates predictions separately."""
    if (
        policy not in POLICIES
        or min(budgets) < sampling.START
        or max(budgets) > len(prior)
    ):
        raise ValueError("Unknown policy or invalid budget")
    rng = np.random.default_rng(seed)
    posterior = k.copy()
    order = list(range(sampling.START))
    seen = [observe(i) for i in order]
    for i in order:
        update_variance(posterior, i)
    while True:
        idx = np.array(order)
        need_pred = len(order) in budgets
        if need_pred or policy in ("feedback", "shuffled"):
            diff = ranks(np.stack(seen)) - ranks(prior[idx])
            if need_pred or policy == "feedback":
                weights, coef = fit(k, idx, diff)
            if need_pred:
                correction = cross[:, :, idx] @ coef
                yield len(order), "profiles", query + 0.25 * correction[0]
                yield (
                    len(order),
                    "mixture",
                    query + 0.25 * (weights[:, None, :] * correction).sum(axis=0),
                )
        if len(order) == max(budgets):
            return
        gain = gains(posterior)
        if policy == "coverage":
            scores = gain[0]
        elif policy == "equal":
            scores = gain.mean(axis=0)
        else:
            if policy == "shuffled":
                weights, _ = fit(k, idx, diff[rng.permutation(len(idx))])
            scores = weights.mean(axis=1) @ gain
        scores[idx] = -np.inf
        choice = int(np.argmax(scores))
        if choice in order:
            raise RuntimeError("Repeated purchase")
        order.append(choice)
        seen.append(observe(choice))
        update_variance(posterior, choice)


def block(job):
    field, reference, phase, mask, start, stop = job
    maps = sampling.features(field.xy, field.x)
    for repeat in range(start, stop):
        seed = SEEDS[phase] + repeat
        pool, test = sampling.splits(field.xy, seed, region=mask == "region")
        k, cross = kernels(maps, reference, pool, test)
        for policy in POLICIES:
            estimates = list(
                predictions(
                    k,
                    cross,
                    reference[pool],
                    reference[test],
                    lambda i, pool=pool: field.y[pool[i]],
                    policy,
                    seed,
                )
            )
            for n, model, pred in estimates:
                yield (
                    phase,
                    mask,
                    repeat,
                    field.donor,
                    field.name,
                    policy,
                    model,
                    n,
                    float(sampling.rho(field.y[test], pred).mean()),
                )


def run_block(job):
    return list(block(job))


def jobs(data, original, fresh):
    for task, fields, _ in links.studies(data):
        if task != "rna_to_protein":
            continue
        for donor in sorted({f.donor for f in fields}):
            train = [f for f in fields if f.donor != donor]
            test = [f for f in fields if f.donor == donor]
            priors = calibration.prior_for_donor(train, [(f.xy, f.x) for f in test])
            for field, prior in zip(test, priors, strict=True):
                for phase, n in (("original", original), ("fresh", fresh)):
                    for mask in ("scattered", "region"):
                        for start in range(0, n, 4):
                            yield field, prior, phase, mask, start, min(start + 4, n)


def summarize(records):
    cols = [
        "phase",
        "mask",
        "repeat",
        "donor",
        "image",
        "policy",
        "model",
        "sites",
        "rho",
    ]
    df = pd.DataFrame(records, columns=cols)
    base = ["phase", "mask", "policy", "model", "sites"]
    by_seed = df.groupby(base + ["repeat", "donor"]).rho.mean()
    by_donor = by_seed.groupby(base + ["donor"]).mean().reset_index()
    overall = by_seed.groupby(base).mean().reset_index()
    wide = by_seed.groupby(base + ["repeat"]).mean().unstack(["policy", "model"])
    deltas = []
    for comparator in (
        ("coverage", "mixture"),
        ("coverage", "profiles"),
        ("equal", "mixture"),
        ("shuffled", "mixture"),
    ):
        diffs = wide["feedback", "mixture"] - wide[comparator]
        for keys, vals in diffs.groupby(["phase", "mask", "sites"]):
            deltas.append(
                [
                    *keys,
                    *comparator,
                    vals.mean(),
                    len(vals),
                    int((vals > 1e-12).sum()),
                    float(vals.quantile(0.1)),
                    float(vals.quantile(0.9)),
                ]
            )
    pairs = pd.DataFrame(
        deltas,
        columns=[
            "phase",
            "mask",
            "sites",
            "against_policy",
            "against_model",
            "gain",
            "pairs",
            "wins",
            "p10",
            "p90",
        ],
    )
    return {"summary": overall, "donors": by_donor, "paired": pairs}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/night/policy"))
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--original", type=int, default=32)
    p.add_argument("--fresh", type=int, default=256)
    args = p.parse_args()
    if (
        min(args.jobs, args.original, args.fresh) < 1
        or args.original > SEEDS["fresh"] - SEEDS["original"]
    ):
        p.error("Use positive sizes and disjoint seed ranges")
    args.out.mkdir(exist_ok=True, parents=True)
    tasks = list(jobs(args.data, args.original, args.fresh))
    records = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, rows in enumerate(pool.map(run_block, tasks), 1):
            records.extend(rows)
            if i == 1 or i % 8 == 0 or i == len(tasks):
                print(f"Finished {i} of {len(tasks)} paired blocks.", flush=True)
    result = summarize(records)
    for name, frame in result.items():
        frame.to_csv(args.out / (name + ".csv"), index=False, float_format="%.8f")
    print(result["paired"].query("sites==15").to_string(index=False))


if __name__ == "__main__":
    main()
