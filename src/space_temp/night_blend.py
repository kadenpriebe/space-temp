"""Select the cross-lab prior weight by withholding only purchased protein sites."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from . import external, night_paired, sampling
from . import night_bridge as bridge
from .transfer import ranks

SEEDS = {"original": bridge.SEED, "fresh": 41210001}
BUDGETS = bridge.BUDGETS
PENALTY = 8.0
SPLITS = 5
BASE = (0, "reference")
PRIMARY = (15, "calibrated")
SIMPLE = ("half", "budget", "pooled", "misassigned")
COMPARISONS = {"zero": BASE, **{m: (15, m) for m in ("full", "measured", *SIMPLE)}}


def standard(values):
    """Centered, unit-RMS ranks. A constant column contributes zero."""
    q = ranks(values)
    sd = np.sqrt(np.mean(q**2, axis=0))
    return np.divide(q, sd, out=np.zeros_like(q), where=sd > 0)


def budget_weight(n):
    return 15.0 / (15 + n)


def partitions(n, seed):
    """Keep every partition inside the current budget. Never group on outcomes."""
    if n not in BUDGETS:
        raise ValueError("Unknown panel size")
    k = 2 if n == 5 else 3 if n == 15 else 5
    rng = np.random.default_rng([seed, n, 982451653])
    for _ in range(SPLITS):
        folds = np.array_split(rng.permutation(n), k)
        for j, val in enumerate(folds):
            yield np.concatenate(folds[:j] + folds[j + 1 :]), val


def inner_predict(k, train, val, observed_train):
    """Refit using only the permitted training ranks."""
    if np.intersect1d(train, val).size or len(observed_train) != len(train):
        raise ValueError("Acquired validation outcomes cannot enter inner fits")
    gram = k[np.ix_(train, train)] + sampling.NOISE * np.eye(len(train))
    return k[np.ix_(val, train)] @ np.linalg.solve(gram, ranks(observed_train))


def shrink(numerator, denominator, n):
    """Closed-form regularized interpolation coefficient, constrained to [0, 1]."""
    return np.clip(
        (numerator + PENALTY * budget_weight(n)) / (denominator + PENALTY), 0, 1
    )


def weights(k, ref, observed, seed):
    n = len(observed)
    if k.shape != (n, n) or ref.shape != observed.shape:
        raise ValueError("Only the purchased subset can enter calibration")
    numerator = np.zeros(ref.shape[1])
    denominator = np.zeros_like(numerator)
    for train, val in partitions(n, seed):
        estimate = inner_predict(k, train, val, observed[train])
        a, b, y = np.split(
            standard(np.hstack([ref[val], estimate, observed[val]])), 3, axis=1
        )
        direction = a - b
        numerator += (direction * (y - b)).sum(axis=0) / SPLITS
        denominator += (direction**2).sum(axis=0) / SPLITS
    marker = shrink(numerator, denominator, n)
    pooled = shrink(numerator.mean(), denominator.mean(), n)
    return marker, pooled


def mix(reference, measured, marker, pooled, n):
    """Use predicted ranks only. The actual test measurements are unavailable."""
    a, b = standard(reference), standard(measured)
    if a.shape != b.shape or marker.shape != (a.shape[1],):
        raise ValueError("Expected a weight per protein")

    def blend(w):
        return b + w * (a - b)

    return {
        "half": [blend(0.5)],
        "budget": [blend(budget_weight(n))],
        "pooled": [blend(pooled)],
        "calibrated": [blend(marker)],
        "misassigned": [blend(np.roll(marker, i)) for i in range(1, len(marker))],
    }


def forecasts(design, reference, pool, test, read, seed, budgets=BUDGETS):
    if len(np.intersect1d(pool, test)) or len(np.unique(pool)) != len(pool):
        raise ValueError("Invalid candidate or hidden test sets")
    _, kernel, cross = design
    path = bridge.plans(kernel, budgets)["coverage"]
    prior, query = reference[pool], reference[test]
    outputs = {BASE: [query]}
    learned = {}
    seen = []
    for n in budgets:
        idx = path[:n]
        seen.extend(read(pool[path[len(seen) : n]]))
        observed = np.stack(seen)
        marker, pooled = weights(kernel[np.ix_(idx, idx)], prior[idx], observed, seed)
        learned[n] = (marker, pooled)
        original = dict(bridge.update(kernel, cross, idx, observed, prior, query))
        for name, pred in original.items():
            outputs[n, name] = [pred]
        for name, preds in mix(query, original["measured"], marker, pooled, n).items():
            outputs[n, name] = preds
    return outputs, learned


def section_replay(xy, x, prior, read, mask, seed0, repeats):
    maps = sampling.features(xy, x)
    scores = []
    learned = []
    for repeat in range(repeats):
        seed = seed0 + repeat
        pool, test = sampling.splits(xy, seed, region=mask == "region")
        design = sampling.design(maps, pool, test)["profiles"]
        predictions, params = forecasts(design, prior, pool, test, read, seed)
        metrics = bridge.score(predictions, read(test))
        scores.extend((repeat, n, m, *r) for (n, m), r in metrics.items())
        learned.extend((n, p, *w) for n, (w, p) in params.items())
    return (
        pd.DataFrame(scores, columns=["repeat", "sites", "model", *external.markers]),
        pd.DataFrame(learned, columns=["sites", "pooled", *external.markers])
        .groupby("sites", as_index=False)
        .mean(),
    )


def replay(data, extra=None, repeats=bridge.REPEATS):
    night_paired.sources(data, extra)
    train = night_paired.source_fit(data)
    inputs = {}
    for section in night_paired.SECTIONS:
        obs, xy, x = night_paired.load_rna(data, section, extra=extra)
        inputs[section] = (
            obs,
            xy,
            x,
            ranks(night_paired.forecast(train, xy, x)["multiscale"]),
        )
    frames = []
    fitted = []
    for section, (obs, xy, x, prior) in inputs.items():
        tissue, _, acc = night_paired.SECTIONS[section]
        path = night_paired.path_for(data, f"{acc}_{section}_Protein.h5ad", extra)
        with h5py.File(path, "r") as h:
            reader = bridge.panel_reader(h, obs, xy)
            for phase, seed0 in SEEDS.items():
                for mask in bridge.MASKS:
                    output, params = section_replay(
                        xy, x, prior, reader, mask, seed0, repeats
                    )
                    metadata = {
                        "section": section,
                        "tissue": tissue,
                        "phase": phase,
                        "mask": mask,
                    }
                    frames.append(output.assign(**metadata))
                    fitted.append(params.assign(**metadata))
                    print("Scored", section, phase, mask, repeats, flush=True)
    return pd.concat(frames, ignore_index=True), pd.concat(fitted, ignore_index=True)


def summarize(frame):
    keys = ["phase", "tissue", "mask"]
    arm = ["sites", "model"]
    bysection = keys + ["section"] + arm
    targets = frame.groupby(bysection, as_index=False)[external.markers].mean()
    seen = frame.assign(rho=frame[external.markers].mean(axis=1))
    sections = seen.groupby(bysection, as_index=False).rho.mean()
    summary = sections.groupby(keys + arm, as_index=False).rho.mean()
    rows = []
    wide = seen.groupby(keys + ["repeat"] + arm).rho.mean().unstack(arm)
    for (phase, tissue, mask), scores in wide.groupby(keys):
        for against, armkey in COMPARISONS.items():
            change = scores[PRIMARY] - scores[armkey]
            rows.append(
                (
                    phase,
                    tissue,
                    mask,
                    against,
                    change.mean(),
                    len(change),
                    int((change > 0).sum()),
                    change.quantile(0.1),
                    change.quantile(0.9),
                )
            )
    paired = pd.DataFrame(
        rows, columns=keys + ["versus", "gain", "masks", "wins", "p10", "p90"]
    )
    return {
        "targets": targets,
        "sections": sections,
        "summary": summary,
        "paired": paired,
    }


def decisions(sections):
    x = (
        sections[sections.tissue == "tonsil"]
        .set_index(["phase", "mask", "section", "sites", "model"])
        .rho.unstack(["sites", "model"])
    )
    expected = {
        (phase, mask, section)
        for phase in SEEDS
        for mask in bridge.MASKS
        for section in ("A1_TNSL", "D1_TNSL")
    }
    if set(x.index) != expected or x.isna().any().any():
        raise ValueError("Need complete paired comparisons across both mask sets")
    avg = x.groupby(["phase", "mask"]).mean()
    passed = bool(
        ((x[PRIMARY] - x[BASE]) > 0).all()
        and ((avg[PRIMARY] - avg[BASE]) >= 0.02).all()
        and (avg[PRIMARY] > avg[15, "full"]).all()
    )
    marker_specific = all((avg[PRIMARY] > avg[15, m]).all() for m in SIMPLE)
    return passed, marker_specific


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument(
        "--extra", type=Path, help="Separate folder for the six supplementary inputs"
    )
    p.add_argument("--out", type=Path, default=Path("runs/night/blend"))
    p.add_argument("--repeats", type=int, default=bridge.REPEATS)
    args = p.parse_args()
    if not 1 <= args.repeats <= bridge.REPEATS:
        p.error("Use 1 to 128 masks in each set")
    scores, parameters = replay(args.data, args.extra, args.repeats)
    result = summarize(scores)
    result["weights"] = parameters
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in result.items():
        table.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    print(result["paired"].query("tissue=='tonsil'").to_string(index=False))
    if args.repeats == bridge.REPEATS:
        print(
            "Thresholds for overall gain and marker calibration",
            decisions(result["sections"]),
        )


if __name__ == "__main__":
    main()
