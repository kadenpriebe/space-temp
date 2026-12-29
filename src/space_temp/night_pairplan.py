"""Spend additional protein readings to reduce uncertainty in pair orderings."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from . import night_boundary as old
from . import night_learn as base
from . import sampling
from .transfer import ranks

TESTS = {"original": (13001, 32), "fresh": (314000003, 128)}
SCALE = 0.125
N_PAIRS = 2048


def prior_difference(maps, pool, test, a, b):
    """Variance of the noisy differences, using exactly the prediction kernel."""
    similarity = np.zeros(len(a))
    for component, multiplier, share in zip(
        maps, (0.22, 1.0, 1.0), (0.5, 0.25, 0.25), strict=True
    ):
        x = component[pool]
        width = max(np.median(cdist(x, x, "sqeuclidean")), 1e-12) * multiplier
        delta = component[test[a]] - component[test[b]]
        similarity += share * np.exp(-np.sum(delta**2, axis=1) / width)
    return 2 * (1 + sampling.NOISE - similarity)


def utility(k, differences, diagonal, gap, idx):
    """Condition pair gaps and candidate panels on the same purchased sites."""
    coeff = np.linalg.solve(base.gram(k, idx), k[idx])
    variance = np.diag(k) + sampling.NOISE - np.einsum("ij,ij->j", k[idx], coeff)
    influence = differences[:, idx]
    dual = np.linalg.solve(base.gram(k, idx), influence.T)
    conditional = diagonal - np.einsum("ij,ji->i", influence, dual)
    if min(variance.min(), conditional.min()) <= 0:
        raise ValueError("Invalid conditional variance")
    sensitivity = (
        np.mean(np.exp(-(gap**2) / (SCALE**2 * conditional[:, None])), axis=1)
        / conditional
    )
    response = differences - influence @ coeff
    np.square(response, out=response)
    scores = sensitivity @ response / variance
    scores[idx] = -np.inf
    return scores


@dataclass
class Paired:
    a: np.ndarray
    b: np.ndarray
    diagonal: np.ndarray

    def __call__(self, replay, policy, acquired, rng):
        if policy not in ("feedback", "fixed", "shuffled"):
            return old.choose(replay, policy, acquired, rng)
        idx = np.array(list(acquired))
        k, cross = replay.kernel[2], replay.cross[1]
        delta = cross[self.a] - cross[self.b]
        gap = replay.query[self.a] - replay.query[self.b]
        if policy != "fixed":
            error = ranks(np.stack(list(acquired.values()))) - ranks(replay.prior[idx])
            if policy == "shuffled":
                error = error[rng.permutation(len(error))]
            gap += 0.5 * delta[:, idx] @ np.linalg.solve(base.gram(k, idx), error)
        return int(utility(k, delta, self.diagonal, gap, idx).argmax())


def prepare(maps, pool, test, seed):
    if len(test) < 2 or np.intersect1d(pool, test).size:
        raise ValueError("Expected separate targets and at least one pair")
    rng = np.random.default_rng([seed, 774311])
    a = rng.integers(len(test), size=N_PAIRS)
    b = (a + rng.integers(1, len(test), size=N_PAIRS)) % len(test)
    return Paired(a, b, prior_difference(maps, pool, test, a, b))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/night/pairplan"))
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    tables = old.run(args.data, args.jobs, TESTS, prepare)
    ref = pd.read_csv("results/night/boundary/summary.csv")

    def control(frame):
        return (
            frame[(frame.phase == "original") & (frame.policy == "target")]
            .sort_values(["mask", "sites"])
            .rho.to_numpy()
        )

    baseline = control(ref)
    if len(baseline) != 6 or not np.allclose(
        control(tables["summary"]), baseline, atol=5.1e-9, rtol=0
    ):
        raise ValueError("Target plan no longer reproduced")
    args.out.mkdir(exist_ok=True, parents=True)
    for key, frame in tables.items():
        frame.to_csv(args.out / (key + ".csv"), index=False, float_format="%.8f")
    print(tables["decision"])


if __name__ == "__main__":
    main()
