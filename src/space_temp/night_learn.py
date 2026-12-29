"""Learn which protein measurement to request from another donor's simulated choices."""

import argparse
import tarfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import calibration, download, sampling, sweep_links
from .links import rna
from .transfer import ranks

SITES = (5, 10, 15)
POLICIES = (
    "learned",
    "label_free",
    "shuffled",
    "coverage",
    "position",
    "mixed",
    "random",
)
COVER = {"coverage": 0, "position": 1, "mixed": 2}
MASKS = ("scattered", "region")
TRAIN_SEED = 70000003
TRAIN_REPEATS = 128
TESTS = {"original": (13001, 32), "fresh": (90000003, 256)}
CANDIDATES = 32
PROBES = 128
PENALTY = 0.01


@dataclass
class Replay:
    """Locations enter through similarities. No measured targets live here."""

    kernel: np.ndarray
    cross: np.ndarray
    prior: np.ndarray
    query: np.ndarray


@dataclass
class Rules:
    blind: np.ndarray
    adaptive: np.ndarray


@dataclass
class Block:
    field: sweep_links.Field
    maps: tuple
    reference: np.ndarray


def build(maps, reference, pool, test):
    if np.intersect1d(pool, test).size or np.unique(pool).size != len(pool):
        raise ValueError("Candidates must be distinct and outside the scoring set")
    design = sampling.design(maps, pool, test)
    _, profile, profile_cross = design["profiles"]
    _, position, position_cross = design["xy"]
    k = np.stack([profile, position, (profile + position) / 2])
    cross = np.stack([profile_cross, (profile_cross + position_cross) / 2])
    return Replay(k, cross, reference[pool], reference[test])


def gram(k, idx):
    return k[np.ix_(idx, idx)] + sampling.NOISE * np.eye(len(idx))


def corrections(replay, idx, observed):
    """Both predictors see the same measured sites and the same frozen prior."""
    delta = ranks(observed) - ranks(replay.prior[idx])
    for name, k, c, strength in (
        ("mixed", replay.kernel[2], replay.cross[1], 0.5),
        ("original", replay.kernel[0], replay.cross[0], 0.25),
    ):
        yield (
            name,
            replay.query + strength * c[:, idx] @ np.linalg.solve(gram(k, idx), delta),
        )


def marginal(replay, idx, observed, choices, candidate_values, validation):
    """Evaluate each one-step alternative *in source simulations only*.

    The block inverse identity shares one solve across all candidate actions.
    Rerank the entire measured set for each alternative before correcting it.
    """
    if np.intersect1d(idx, choices).size:
        raise ValueError("Cannot acquire an already observed panel")
    k, c = replay.kernel[2], replay.cross[1]
    n, m, p = len(idx), len(choices), observed.shape[1]
    inv = np.linalg.inv(gram(k, idx))
    base = c[:, idx] @ inv
    before = replay.query + 0.5 * base @ (ranks(observed) - ranks(replay.prior[idx]))
    old = sampling.rho(validation, before).mean()

    def augmented(seen, new):
        return ranks(
            np.concatenate(
                [np.broadcast_to(seen[:, None, :], (n, m, p)), new[None, :, :]]
            )
        )

    delta = augmented(observed, candidate_values) - augmented(
        replay.prior[idx], replay.prior[choices]
    )
    col = k[np.ix_(choices, idx)]
    weights = col @ inv
    variance = k[choices, choices] + sampling.NOISE - np.sum(weights * col, axis=1)
    influence = (c[:, choices] - base @ col.T) / variance
    error = delta[-1] - np.einsum("cn,ncp->cp", weights, delta[:-1])
    shift = (base @ delta[:-1].reshape(n, -1)).reshape(len(validation), m, p)
    after = replay.query[:, None, :] + 0.5 * (shift + influence[:, :, None] * error)
    return sampling.rho(validation[:, None, :], after).mean(axis=1) - old


def decision_features(kernels, prior, idx, errors=None):
    """Describe remaining sites. Supply rank errors only for the feedback rule."""
    if errors is not None and errors.shape != prior[idx].shape:
        raise ValueError("Rank errors may describe only purchased sites")
    available = np.setdiff1d(np.arange(len(prior)), idx)
    known = [(prior**2).mean(axis=1), np.max(abs(prior), axis=1)]
    feedback = []
    terms = []
    shifts = []
    for k in kernels:
        col = k[:, idx]
        inv = np.linalg.inv(gram(k, idx))
        influence = col @ inv
        post = k - influence @ col.T
        variance = np.maximum(0, post.diagonal())
        gain = np.einsum("ij,ij->j", post, post) / (sampling.NOISE + variance)
        err = prior - influence @ prior[idx]
        terms.append(gain)
        known.extend(
            [
                variance,
                k.mean(axis=1),
                col.max(axis=1),
                influence.sum(axis=1),
                (influence**2).sum(axis=1),
                (err**2).mean(axis=1),
                (err * prior).mean(axis=1),
            ]
        )
        if errors is not None:
            shift = influence @ errors
            shifts.append(shift)
            loo = (inv @ errors) / inv.diagonal()[:, None]
            local = col**2
            local /= np.maximum(local.sum(axis=1, keepdims=True), 1e-12)
            feedback.extend(
                [
                    (shift**2).mean(axis=1),
                    (shift * prior).mean(axis=1),
                    (shift * err).mean(axis=1),
                    local @ (errors**2).mean(axis=1),
                    local @ (loo**2).mean(axis=1),
                    ((influence**2) @ (errors**2)).mean(axis=1),
                ]
            )

    # Percentiles within the action set keep spatial blocks on comparable scales.
    gains = np.column_stack(terms)[available]
    fixed = ranks(np.column_stack([gains, np.column_stack(known)[available]]))
    time = (len(idx) - 9.5) / 5

    def expand(q):
        return np.hstack(
            [q, q * q, time * q, *[q * fixed[:, j, None] for j in range(3)]]
        )

    blind = expand(fixed)
    if errors is None:
        return available, blind, None, gains
    feedback.append(((shifts[0] - shifts[1]) ** 2).mean(axis=1))
    adaptive = ranks(np.column_stack(feedback)[available])
    scale = np.sqrt(np.mean(errors**2))
    all_features = np.hstack([blind, expand(adaptive), scale * fixed, scale * adaptive])
    return available, blind, all_features, gains


def fit_rules(moment, count, n_blind):
    """Fit two standardized ridge models from within-decision centered statistics."""

    def fit(d):
        covariance = moment[:d, :d] / count
        scale = np.sqrt(np.maximum(0, covariance.diagonal()))
        scale[scale < 1e-8] = 1.0
        gram_z = covariance / scale[:, None] / scale
        cov_y = moment[:d, -1] / count / scale
        return np.linalg.solve(gram_z + PENALTY * np.eye(d), cov_y) / scale

    return Rules(fit(n_blind), fit(len(moment) - 1))


def episode(block, mask, seed, policy, rules):
    """Supervise one source episode. Never call with an outer evaluation donor."""
    field = block.field
    pool, test = sampling.splits(field.xy, seed, region=mask == "region")
    rng = np.random.default_rng([seed, 32452843])
    probes = rng.choice(test, PROBES, replace=False)
    trial = build(block.maps, block.reference, pool, probes)
    selected = list(range(sampling.START))
    rows = []
    diagnostics = []
    for _ in range(SITES[-1] - sampling.START):
        idx = np.array(selected)
        measured = field.y[pool[idx]]
        residual = ranks(measured) - ranks(trial.prior[idx])
        available, blind, adaptive, gains = decision_features(
            trial.kernel, trial.prior, idx, residual
        )

        # Commit to the next step independently of its simulated value.
        if policy == "random":
            step = available[0]
        elif policy == "mixed":
            step = available[gains[:, 2].argmax()]
        elif policy == "label_free":
            step = available[(blind @ rules.blind).argmax()]
        elif policy == "learned":
            step = available[(adaptive @ rules.adaptive).argmax()]
        else:
            raise ValueError("Unknown training trajectory")
        subset = rng.choice(len(available), CANDIDATES, replace=False)
        options = available[subset]
        utilities = marginal(
            trial, idx, measured, options, field.y[pool[options]], field.y[probes]
        )
        state = np.column_stack([adaptive[subset], utilities])
        rows.append(state - state.mean(axis=0))
        if rules is not None:
            diagnostics.append(
                [
                    utilities.mean(),
                    utilities[(blind[subset] @ rules.blind).argmax()],
                    utilities[(adaptive[subset] @ rules.adaptive).argmax()],
                    utilities[gains[subset, 2].argmax()],
                ]
            )
        selected.append(step)
    return np.vstack(rows), blind.shape[1], diagnostics


def training_chunk(job):
    block, mask, seed, rules = job
    behavior = ("random", "mixed") if rules is None else ("label_free", "learned")
    rows = []
    diagnostic = []
    for j in range(8):
        values, n_blind, diag = episode(block, mask, seed + j, behavior[j % 2], rules)
        rows.append(values)
        diagnostic.extend(diag)
    x = np.vstack(rows)
    return x.T @ x, len(x), n_blind, diagnostic


def practice_blocks(train):
    if len({f.donor for f in train}) != 1:
        raise ValueError("Train the policy on only one outer donor")
    blocks = sweep_links.inner_fields(train)
    for i, field in enumerate(blocks):
        fit = blocks[:i] + blocks[i + 1 :]
        ref = calibration.prior_for_donor(fit, [(field.xy, field.x)])[0]
        yield Block(field, sampling.features(field.xy, field.x), ref)


def train_policy(train, pool):
    blocks = list(practice_blocks(train))
    rules = None
    count = 0
    moment = None
    diagnostics = []
    for stage in range(2):
        jobs = []
        for i, block in enumerate(blocks):
            for j, mask in enumerate(MASKS):
                seed = TRAIN_SEED + stage * 10000 + i * 1000 + j * 500
                for offset in range(0, TRAIN_REPEATS, 8):
                    jobs.append((block, mask, seed + offset, rules))
        for batch, (stat, n, n_blind, diag) in enumerate(
            pool.map(training_chunk, jobs), 1
        ):
            if moment is None:
                moment = np.zeros_like(stat)
            moment += stat
            count += n
            diagnostics.extend(diag)
            if batch % 16 == 0 or batch == len(jobs):
                print(
                    "Source",
                    train[0].donor,
                    "round",
                    stage + 1,
                    "batch",
                    batch,
                    "of",
                    len(jobs),
                    flush=True,
                )
        rules = fit_rules(moment, count, n_blind)
    averages = np.mean(diagnostics, axis=0)
    stats = {
        "source_donor": train[0].donor,
        "episodes": len(blocks) * len(MASKS) * TRAIN_REPEATS * 2,
        "candidate_actions": count,
        "round_two_decisions": len(diagnostics),
        **dict(
            zip(("uniform", "label_free", "learned", "mixed"), averages, strict=True)
        ),
    }
    return rules, stats


def acquire(replay, rules, policy, read, seed):
    """Use an observation callback so the policy has no access to unqueried values."""
    if policy not in POLICIES:
        raise ValueError("Unknown selection rule")
    rng = np.random.default_rng([seed, 49979687])
    acquired = {i: read(i) for i in range(sampling.START)}
    while True:
        idx = np.array(list(acquired))
        observed = np.stack(list(acquired.values()))
        if len(idx) in SITES:
            for name, forecast in corrections(replay, idx, observed):
                yield len(idx), name, forecast
        if len(idx) == SITES[-1]:
            return
        if policy == "random":
            selected = len(idx)
        elif policy in COVER:
            selected = sampling.choose(
                replay.kernel[COVER[policy]], None, acquired, "coverage"
            )
        else:
            errors = None
            if policy != "label_free":
                errors = ranks(observed) - ranks(replay.prior[idx])
                if policy == "shuffled":
                    errors = errors[rng.permutation(len(idx))]
            available, blind, features, _ = decision_features(
                replay.kernel, replay.prior, idx, errors
            )
            scores = (
                blind @ rules.blind
                if policy == "label_free"
                else features @ rules.adaptive
            )
            selected = int(available[scores.argmax()])
        if selected in acquired:
            raise RuntimeError("Repeated measurement")
        acquired[selected] = read(selected)


def test_chunk(job):
    block, rules, phase, mask, start, stop = job
    field = block.field
    rows = []
    for repeat in range(start, stop):
        seed = TESTS[phase][0] + repeat
        pool, test = sampling.splits(field.xy, seed, region=mask == "region")
        replay = build(block.maps, block.reference, pool, test)
        predictions = [("reference", "zero", 0, replay.query)]
        for policy in POLICIES:
            scores = acquire(
                replay, rules, policy, lambda i, pool=pool: field.y[pool[i]], seed
            )
            predictions.extend((policy, model, n, pred) for n, model, pred in scores)
        # All action sequences and predictions are fixed before reading scoring values.
        truth = field.y[test]
        for policy, model, n, pred in predictions:
            rows.append(
                (
                    phase,
                    mask,
                    repeat,
                    field.donor,
                    field.name,
                    policy,
                    model,
                    n,
                    sampling.rho(truth, pred).mean(),
                )
            )
    return rows


def evaluation_jobs(train, test, rules):
    if {f.donor for f in train} & {f.donor for f in test}:
        raise ValueError("Evaluation donor entered the training set")
    priors = calibration.prior_for_donor(train, [(f.xy, f.x) for f in test])
    for f, prior in zip(test, priors, strict=True):
        block = Block(f, sampling.features(f.xy, f.x), prior)
        for phase, (_, n) in TESTS.items():
            for mask in MASKS:
                for j in range(0, n, 8):
                    yield block, rules, phase, mask, j, min(n, j + 8)


def summarize(records):
    columns = [
        "phase",
        "mask",
        "repeat",
        "donor",
        "field",
        "policy",
        "model",
        "sites",
        "rho",
    ]
    frame = pd.DataFrame(records, columns=columns)
    keys = ["phase", "mask", "policy", "model", "sites"]
    by_donor = frame.groupby(keys + ["repeat", "donor"]).rho.mean()
    donors = by_donor.groupby(keys + ["donor"]).mean().reset_index()
    overall = by_donor.groupby(keys).mean().reset_index()
    final = (
        by_donor.groupby(keys + ["repeat"])
        .mean()
        .xs(15, level="sites")
        .unstack(["policy", "model"])
    )
    rows = []
    for (phase, mask), group in final.groupby(["phase", "mask"]):
        for policy, model in [(p, "mixed") for p in POLICIES if p != "learned"] + [
            ("coverage", "original")
        ]:
            delta = group["learned", "mixed"] - group[policy, model]
            rows.append(
                (
                    phase,
                    mask,
                    policy,
                    model,
                    delta.mean(),
                    len(delta),
                    int((delta > 0).sum()),
                    delta.quantile(0.1),
                    delta.quantile(0.9),
                )
            )
    paired = pd.DataFrame(
        rows,
        columns=[
            "phase",
            "mask",
            "against_policy",
            "against_model",
            "gain",
            "masks",
            "wins",
            "p10",
            "p90",
        ],
    )
    return {"summary": overall, "donors": donors, "paired": paired}


def decisions(paired):
    compare = paired[paired.against_policy == "coverage"]
    feedback = paired[
        paired.against_policy.isin(["position", "mixed", "label_free", "shuffled"])
    ]
    if len(compare) != 8 or len(feedback) != 16:
        raise ValueError("Incomplete policy contrasts")
    original = compare[compare.phase == "original"]
    fresh = compare[compare.phase == "fresh"]
    return bool((original.gain >= 0.010).all() and (fresh.gain > 0).all()), bool(
        (feedback.gain > 0).all()
    )


def run(data, workers):
    path = data / "stonsil.tar"
    download.verify_file(path, download.manifest()[path.name])
    with tarfile.open(path) as z:
        fields = [
            sweep_links.Field(name, "D" if name == "D1" else "A+B", *rna(z, name))
            for name in ("A1", "B1", "D1")
        ]
    records = []
    diagnostics = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        # Lock both policies before computing any outer results.
        trained = {}
        for donor in sorted({f.donor for f in fields}):
            train = [f for f in fields if f.donor != donor]
            trained[donor], stats = train_policy(train, pool)
            diagnostics.append(stats)
        for donor, rules in trained.items():
            train = [f for f in fields if f.donor != donor]
            test = [f for f in fields if f.donor == donor]
            jobs = list(evaluation_jobs(train, test, rules))
            for i, rows in enumerate(pool.map(test_chunk, jobs), 1):
                records.extend(rows)
                if i % 16 == 0 or i == len(jobs):
                    print("Held out", donor, "batch", i, "of", len(jobs), flush=True)
    return {**summarize(records), "source": pd.DataFrame(diagnostics)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/night/learn"))
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if args.jobs < 1:
        p.error("Need a positive worker count")
    results = run(args.data, args.jobs)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, frame in results.items():
        frame.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    print(results["paired"].to_string(index=False))
    print(
        "Thresholds for overall gain and feedback attribution",
        decisions(results["paired"]),
    )


if __name__ == "__main__":
    main()
