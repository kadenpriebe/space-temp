"""Can a held-out donor's protein panel improve on spatial trends in ion signals?"""

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from . import sweep_links as sl
from .transfer import ranks

ORIGINAL = ("original", 0.005)
POSITIONS = ("original", "radial", "degree2", "degree3", "degree4")
MOLECULAR = ("local/rank", "spatial/rank_three")
STRENGTHS = (0.25, 0.5, 1.0)
SHUFFLES = 64
SEED = 94207


def position(xy):
    """Center each image separately. Preserve the supplied axis directions."""
    d = xy - xy.mean(axis=0)
    radius2 = np.sum(d**2, axis=1)
    terms = {
        "original": np.column_stack((d, d**2)),
        "radial": np.column_stack((radius2, radius2**2)),
    }
    for degree in (2, 3, 4):
        terms[f"degree{degree}"] = np.column_stack(
            [
                d[:, 0] ** i * d[:, 1] ** (k - i)
                for k in range(1, degree + 1)
                for i in range(k + 1)
            ]
        )
    return {key: sl.standardize(x) for key, x in terms.items()}


def orientations(xy):
    """Four rotations, with and without reflection, excluding the identity."""
    for swap, sx, sy in product((False, True), (1, -1), (1, -1)):
        if swap or sx < 0 or sy < 0:
            yield (xy[:, ::-1] if swap else xy) * np.array([sx, sy])


def features(xy, proteins):
    bank = sl.features(xy, proteins)
    return {**position(xy), **{k: bank[k] for k in MOLECULAR}}


def residuals(xs, basis):
    return {k: sl.project(xs[k], xs[basis]) for k in MOLECULAR}


def validation(train, candidates):
    """All candidate predictions on leave-one-field-out splits in one donor."""
    for spec in candidates:
        preds = [
            sl.predict(train[:j] + train[j + 1 :], [xs], spec)[0]
            for j, (xs, _) in enumerate(train)
        ]
        yield spec, preds


def score(preds, train):
    values = [sl.spearman(p, y) for p, (_, y) in zip(preds, train, strict=True)]
    return float(np.median(np.mean(values, axis=0)))


def select(train):
    """Choose a position model first, then a common correction for all channels."""
    if len(train) < 2:
        raise ValueError("Need at least two training fields")
    loc = product(POSITIONS, sl.PENALTIES)
    best, base, trend = max(
        ((score(preds, train), spec, preds) for spec, preds in validation(train, loc)),
        key=lambda item: item[0],
    )
    key, _ = base
    adjusted = [(residuals(xs, key), sl.project(y, xs[key])) for xs, y in train]
    candidates = []
    for spec, preds in validation(adjusted, product(MOLECULAR, sl.PENALTIES)):
        for scale in STRENGTHS:
            combined = [t + scale * p for t, p in zip(trend, preds, strict=True)]
            candidates.append((score(combined, train), spec, scale))
    value, correction, scale = max(candidates, key=lambda item: item[0])
    return base, best, correction, value, scale, adjusted


def spatial_components(predictions):
    """Summarize signed patterns from in-sample position fits, equal weight per image."""
    pooled = np.vstack([(p - p.mean(axis=0)) / np.sqrt(len(p)) for p in predictions])
    _, s, vt = np.linalg.svd(pooled, full_matrices=False)
    return vt[:2], np.cumsum(s[:2] ** 2) / (s @ s)


@dataclass
class Estimate:
    basis: np.ndarray
    original: np.ndarray
    trend: np.ndarray
    delta: np.ndarray
    shifted: list[np.ndarray]
    axes: np.ndarray


def forecast(train, observed):
    """Query pairs contain only positions and the visible protein panel."""
    fit = [(features(f.xy, f.x), ranks(f.y)) for f in train]
    base, best, correction, value, scale, adjusted = select(fit)
    key, penalty = base
    xs = [features(xy, x) for xy, x in observed]
    trend = sl.predict(fit, xs, base)
    original = sl.predict(fit, xs, ORIGINAL)
    delta = sl.predict(adjusted, [residuals(x, key) for x in xs], correction)
    axes, explained = spatial_components(sl.predict(fit, [x for x, _ in fit], base))
    predictions = []
    for j, (xy, _) in enumerate(observed):
        shifted = [position(other) for other in orientations(xy)]
        predictions.append(
            Estimate(
                xs[j][key],
                original[j],
                trend[j],
                scale * delta[j],
                sl.predict(fit, shifted, base),
                axes,
            )
        )
    choices = {
        "position": key,
        "penalty": penalty,
        "inner_position": best,
        "protein": correction[0],
        "protein_penalty": correction[1],
        "inner_plus_protein": value,
        "nonzero_strength": scale,
        "selected_strength": scale if value > best else 0.0,
        "fraction_rank1": explained[0],
        "fraction_rank2": explained[1],
        "minority_sign": min(np.sum(axes[0] > 0), np.sum(axes[0] < 0)),
    }
    return predictions, choices


def identity_check(prediction, truth_ranks, basis=None):
    """Score both the correct columns and the mean of all incorrect matches."""
    p = ranks(prediction)
    q = truth_ranks
    if basis is not None:
        p = sl.project(p, basis)
        q = sl.project(q, basis)
    if p.shape != q.shape or p.shape[1] < 2:
        raise ValueError("Need matched panels with at least two channels")
    pn = np.linalg.norm(p, axis=0)
    qn = np.linalg.norm(q, axis=0)
    if np.any(pn < 1e-12) or np.any(qn < 1e-12):
        raise ValueError("A channel is constant")
    p = p / pn
    q = q / qn
    matched = np.sum(p * q, axis=0)
    wrong = np.sum((p.sum(axis=1, keepdims=True) - p) * q, axis=0) / (p.shape[1] - 1)
    return matched, wrong


def tile_order(xy, rng):
    _, tile = np.unique(np.floor(xy / 2), axis=0, return_inverse=True)
    order = np.arange(len(xy))
    for k in np.unique(tile):
        ids = np.flatnonzero(tile == k)
        order[ids] = rng.permutation(ids)
    return order


def diagnostics(xy, truth_ranks, estimates, keep, rng):
    trend, delta = estimates.trend, estimates.delta
    total = trend + delta
    primary = total if keep else trend
    out = {"original": sl.spearman(estimates.original, truth_ranks)}
    for k in (1, 2):
        axes = estimates.axes[:k]
        out[f"rank{k}"] = sl.spearman((trend @ axes.T) @ axes, truth_ranks)
    out["position"], out["position_wrong_channel"] = identity_check(trend, truth_ranks)
    out["primary"], out["primary_wrong_channel"] = identity_check(primary, truth_ranks)
    out["force_nonzero"] = sl.spearman(total, truth_ranks)
    out["partial"], out["partial_wrong_channel"] = identity_check(
        delta, truth_ranks, estimates.basis
    )
    out["reoriented_position"] = np.mean(
        [sl.spearman(t, truth_ranks) for t in estimates.shifted], axis=0
    )
    out["tile_shuffle"] = np.mean(
        [
            sl.spearman(trend + delta[tile_order(xy, rng)], truth_ranks)
            for _ in range(SHUFFLES)
        ],
        axis=0,
    )
    return out


def run(fields, channels):
    rows, settings = [], []
    rng = np.random.default_rng(SEED)
    for donor in sorted({f.donor for f in fields}):
        train = [f for f in fields if f.donor != donor]
        test = [f for f in fields if f.donor == donor]
        forecasts, choices = forecast(train, [(f.xy, f.x) for f in test])
        settings.append({"held_out": donor, **choices})
        for field, estimates in zip(test, forecasts, strict=True):
            scores = diagnostics(
                field.xy,
                ranks(field.y),
                estimates,
                choices["selected_strength"] > 0,
                rng,
            )
            for method, values in scores.items():
                rows.extend(
                    (donor, field.name, method, target, rho)
                    for target, rho in zip(channels, values, strict=True)
                )
    frame = pd.DataFrame(rows, columns=["held_out", "field", "method", "target", "rho"])
    per_donor = frame.groupby(["method", "held_out", "target"]).rho.mean()
    per_target = per_donor.groupby(["method", "target"]).mean().unstack("method")
    summary = per_donor.groupby(["method", "held_out"]).median().unstack()
    summary["both"] = per_target.median()
    by_field = frame.groupby(["field", "method"]).rho.median().unstack()
    return summary, per_target, by_field, pd.DataFrame(settings).set_index("held_out")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs/night/ions"))
    args = parser.parse_args()
    task, fields, channels = next(sl.studies(args.data))
    if task != "protein_to_mass" or len(channels) != 189:
        raise ValueError("Expected the original mass panel")
    frames = run(fields, channels)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, frame in zip(
        ["summary", "channels", "fields", "choices"], frames, strict=True
    ):
        frame.to_csv(args.out / f"{name}.csv", float_format="%.8f")
    print(frames[0])


if __name__ == "__main__":
    main()
