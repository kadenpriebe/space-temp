"""Simulate choosing ten new panel measurements, keeping scoring locations sealed."""

import argparse
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from .download import manifest, verify_dataset
from .links import ions, rna
from .transfer import ranks

POLICIES = ("random", "spaced", "representative", "uncertainty", "coverage", "adaptive")
BUDGETS = (0, 1, 5, 10)
NOISE = 0.25
START = 5
POOL = 320
# Mixed is the original locked prior. The others are sensitivity checks.
PRIORS = {"mixed": (0, 1, 2), "xy": (0,), "profiles": (1, 2)}


def fields(data):
    with tarfile.open(data / "stonsil.tar") as archive:
        for name in ("A1", "B1", "D1"):
            yield (
                "rna_to_protein",
                "D" if name == "D1" else "A+B",
                name,
                rna(archive, name),
            )
    for path in sorted(data / n for n in manifest() if n.endswith(".fcs")):
        field, _ = ions(path)
        yield "protein_to_mass", path.stem[5], path.stem, field


def splits(xy, seed, region=False):
    """Randomly order candidates. Restrict selection to a pool disjoint from scoring sites."""
    rng = np.random.default_rng(seed)
    ind = rng.permutation(len(xy))
    k = max(16, len(xy) // 4)
    if k + START + BUDGETS[-1] > len(ind):
        raise ValueError("Too few locations for this sampling budget")
    if region:
        d = np.sum((xy[ind].astype(float) - xy[ind[0]]) ** 2, axis=1)
        ind = ind[d.argsort(kind="stable")]
    return rng.permutation(ind[k:])[:POOL], ind[:k]


def features(xy, x):
    """All policies can see the same input panel over the entire image."""
    idx = cKDTree(xy).query(xy, k=9)[1][:, 1:]
    x = ranks(x)
    return (xy.astype(float), x, x[idx].mean(axis=1))


def design(features, pool, test):
    """Unit-variance prior over positions, marker profiles and neighborhood profiles."""
    pieces = []
    dxy = None
    for j, x in enumerate(features):
        d = cdist(x[pool], x[pool], "sqeuclidean")
        if j == 0:
            dxy = d.copy()
        scale = max(np.median(d), 1e-12) * (0.22 if j == 0 else 1.0)
        pieces.append(
            (
                np.exp(-d / scale),
                np.exp(-cdist(x[test], x[pool], "sqeuclidean") / scale),
            )
        )
    return {
        key: (
            dxy,
            np.mean([pieces[i][0] for i in ids], axis=0),
            np.mean([pieces[i][1] for i in ids], axis=0),
        )
        for key, ids in PRIORS.items()
    }


def choose(kernel, dxy, observations, policy):
    """One step. The only panel values accessible here are those already purchased."""
    selected = np.array(list(observations), dtype=int)
    if policy == "random":
        # The pool was uniformly permuted in splits().
        return len(selected)
    if policy == "spaced":
        score = dxy[:, selected].min(axis=1)
    elif policy == "representative":
        # A label-blind alternative. Add the spot improving nearest-profile
        # similarity the most, with no predictive variance calculation.
        closest = kernel[:, selected].max(axis=1)
        score = np.maximum(kernel - closest[:, None], 0).sum(axis=0)
    elif policy in ("coverage", "adaptive", "uncertainty"):
        col = kernel[:, selected]
        gram = col[selected] + NOISE * np.eye(len(selected))
        coef = np.linalg.solve(gram, col.T)
        variance = np.maximum(0, kernel.diagonal() - np.sum(col * coef.T, axis=1))
        if policy == "uncertainty":
            score = variance
        else:
            post = kernel - col @ coef
            # Expected reduction in total posterior variance over the pool.
            score = np.sum(post**2, axis=0) / (NOISE + variance)
            if policy == "adaptive":
                # Weight the reduction toward poorly fitted parts of the observed map.
                y = ranks(np.stack(list(observations.values())))
                inv = np.linalg.inv(gram)
                loo = (inv @ y) / inv.diagonal()[:, None]
                err = (loo**2).mean(axis=1)
                local = (col @ err) / np.maximum(col.sum(axis=1), 1e-12)
                score *= 0.2 + local / max(err.mean(), 1e-12)
    else:
        raise ValueError("Unknown sampling policy")
    score[selected] = -np.inf
    return int(np.argmax(score))


def predict(kernel, cross, observations):
    """Kernel regression on observed ranks only. Never rank hidden outputs jointly."""
    idx = np.array(list(observations), dtype=int)
    gram = kernel[np.ix_(idx, idx)] + NOISE * np.eye(len(idx))
    return cross[:, idx] @ np.linalg.solve(
        gram, ranks(np.stack(list(observations.values())))
    )


def trajectory(design, observe, policy):
    """Only observe(i) is allowed to reveal a new panel value."""
    dxy, kernel, cross = design
    observations = {i: observe(i) for i in range(START)}
    for count in range(BUDGETS[-1] + 1):
        if count in BUDGETS:
            yield count, predict(kernel, cross, observations)
        if count == BUDGETS[-1]:
            break
        choice = choose(kernel, dxy, observations, policy)
        if choice in observations:
            raise RuntimeError("Repeated a measurement")
        observations[choice] = observe(choice)


def rho(truth, pred):
    a, b = ranks(truth), ranks(pred)
    denom = np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0))
    return np.divide(
        (a * b).sum(axis=0), denom, out=np.zeros_like(denom), where=denom > 0
    )


def trial(dataset, donor, name, field, repeats):
    xy, x, y = field
    maps = features(xy, x)
    for regime in ("scattered", "region"):
        for seed in range(repeats):
            pool, test = splits(xy, seed + 13001, region=regime == "region")
            for prior, matrices in design(maps, pool, test).items():
                for policy in POLICIES:
                    for budget, pred in trajectory(
                        matrices, lambda i, pool=pool: y[pool[i]], policy
                    ):
                        yield [
                            dataset,
                            donor,
                            name,
                            regime,
                            seed,
                            prior,
                            policy,
                            budget,
                            float(np.mean(rho(y[test], pred))),
                        ]


def summarize(frame):
    # Average targets within image, then masks within image, then images within donor.
    cols = ["task", "mask", "prior", "policy", "extra"]
    donors = (
        frame.groupby(cols + ["donor", "field"])
        .rho.mean()
        .groupby(cols + ["donor"])
        .mean()
        .reset_index()
    )
    mean = donors.groupby(cols).rho.mean().reset_index()
    return donors, mean


def crossfit(donors):
    """Choose on the other donor, using only the +10 checkpoint and both mask types."""
    results = []
    for task, sub in donors.groupby("task"):
        if sub.donor.nunique() != 2:
            raise ValueError("Expected two donors in each assay")
        for donor in sub.donor.unique():
            dev = sub[(sub.donor != donor) & (sub.extra == 10)]
            test = sub[sub.donor == donor]
            scores = dev.groupby(["prior", "policy"]).rho.mean()
            for arm, models in (
                ("passive", ("random", "spaced")),
                ("representative", ("representative",)),
                ("guided", ("adaptive", "coverage", "uncertainty")),
            ):
                prior, policy = scores[
                    scores.index.get_level_values("policy").isin(models)
                ].idxmax()
                out = test[(test.prior == prior) & (test.policy == policy)].copy()
                out["arm"] = arm
                results.append(out)
    return pd.concat(results, ignore_index=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/search/sampling"))
    p.add_argument("--repeats", type=int, default=32)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("repeats must be positive")
    verify_dataset(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for task, donor, name, field in fields(args.data):
        rows.extend(trial(task, donor, name, field, args.repeats))
        print(name, len(field[0]), "positions", flush=True)
    frame = pd.DataFrame(
        rows,
        columns=[
            "task",
            "donor",
            "field",
            "mask",
            "seed",
            "prior",
            "policy",
            "extra",
            "rho",
        ],
    )
    donors, mean = summarize(frame)
    # Keep one paired trace per mask and policy for robustness diagnostics.
    traces = frame.groupby(
        ["task", "mask", "prior", "policy", "seed", "extra", "donor"]
    ).rho.mean()
    traces = (
        traces.groupby(["task", "mask", "prior", "policy", "seed", "extra"])
        .mean()
        .reset_index()
    )
    compare = traces[traces.extra == 10].pivot(
        index=["task", "mask", "prior", "seed"], columns="policy", values="rho"
    )
    diff = compare.subtract(compare["random"], axis=0)
    wins = (diff > 0).groupby(["task", "mask", "prior"]).sum().reset_index()
    wins["repeats"] = args.repeats
    wins.drop(columns="random", inplace=True)
    for label, out in (
        ("wins_vs_random", wins),
        ("summary", mean),
        ("donors", donors),
        ("selected", crossfit(donors)),
    ):
        out.to_csv(args.out / f"{label}.csv", index=False, float_format="%.8f")
    print(
        mean.pivot(
            index=["task", "mask", "prior", "policy"], columns="extra", values="rho"
        ).round(4)
    )


if __name__ == "__main__":
    main()
