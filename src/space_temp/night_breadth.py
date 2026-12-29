"""Compare training-selected RNA prefixes at equal expected count budgets."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_panel as design
from . import night_rna as nr
from . import sweep_links as baseline
from .transfer import panel, ranks

WIDTHS = (8, 16, 22, 32, 64, 128)
BUDGETS = (32, 128)
DRAWS = 12
KEYS = ["selection", "genes", "budget", "readout"]


def extend(x, spatial, labels):
    """Continue the 22-gene selection rule to the largest requested width."""
    basis = np.zeros((len(x), max(WIDTHS)))
    remaining = np.einsum("ij,ij->j", x, x)
    residual = None if labels is None else labels.copy()
    result = []
    for i in range(max(WIDTHS)):
        if residual is None:
            gain = spatial * remaining
        else:
            strength = x.T @ design.normalize(residual)
            gain = (strength * strength).sum(axis=1) / (remaining + 0.1)
        gain[remaining < 1e-8] = -np.inf
        j = int(np.argmax(gain))
        if not np.isfinite(gain[j]):
            raise ValueError("Too few independent profiles")
        result.append(j)
        q = basis[:, :i]
        b = x[:, j] - q @ (q.T @ x[:, j])
        b /= np.linalg.norm(b)
        basis[:, i] = b
        remaining = np.maximum(0, remaining - (x.T @ b) ** 2)
        remaining[j] = 0
        if residual is not None:
            residual -= np.outer(b, b @ residual)
    return np.array(result)


def gene_orders(train):
    cols, _, x, spatial = design.profiles([replace(f, y=None) for f in train])
    labels = np.vstack([design.normalize(ranks(f.y)) for f in train]) / np.sqrt(
        len(train)
    )
    return {
        "supervised": cols[extend(x, spatial, labels)],
        "spatial": cols[extend(x, spatial, None)],
    }


def count_cap(available):
    """The tightest per-spot count in either smallest panel."""
    return np.minimum.reduce([x[:, : min(WIDTHS)].sum(axis=1) for x in available])


def thin(x, cap, budget, rng):
    """One binomial retention followed by a disjoint split into two halves."""
    total = x.sum(axis=1)
    expected = np.minimum(cap, budget)
    if np.any(total < expected):
        raise ValueError("Requested more than the available counts")
    retain = expected / np.maximum(total, 1)
    kept = rng.binomial(x, retain[:, None])
    first = rng.binomial(kept, 0.5)
    return kept, first, kept - first


def features(counts, pools):
    """Divide only by selected counts. Do not pass the simulation cap to the model."""
    q = ranks(counts / np.maximum(counts.sum(axis=1, keepdims=True), 1))
    return np.column_stack([q] + [baseline.standardize(w @ q) for w in pools])


def observations(test, counts, preds, key, draw, expected):
    """Only the scorer receives held-out protein measurements."""
    for field, x, estimate, target in zip(test, counts, preds, expected, strict=True):
        total = x.sum(axis=1)
        scores = baseline.spearman(estimate, ranks(field.y))
        yield (
            *key,
            field.donor,
            field.name,
            draw,
            np.mean(target),
            total.mean(),
            np.mean(total > 0),
            *scores,
        )


def trial(train, test, name, width, arrays, caps, pools):
    n = len(train)
    y = [ranks(f.y) for f in train]

    def encode(counts, operators):
        return [features(x, p) for x, p in zip(counts, operators, strict=True)]

    x = [a[name][:, :width] for a in arrays]
    full = encode(x, pools)
    base = design.predict(full[:n], y, full[n:])
    yield from observations(
        test,
        x[n:],
        base,
        (name, width, "all", "full"),
        0,
        [a.sum(axis=1) for a in x[n:]],
    )
    for budget in BUDGETS:
        targets = [np.minimum(cap, budget) for cap in caps[n:]]
        for draw in range(1, DRAWS + 1):
            samples = []
            for f, a, cap in zip(train + test, x, caps, strict=True):
                # Separate streams by image, training donor, selection rule and treatment.
                seed = [
                    9057,
                    width,
                    budget,
                    draw,
                    int(name == "spatial"),
                    int(train[0].donor == "D"),
                    *f.name.encode(),
                ]
                samples.append(thin(a, cap, budget, np.random.default_rng(seed)))
            retained, first, second = zip(*samples, strict=True)
            measured = encode(retained, pools)
            matched = design.predict(measured[:n], y, measured[n:])
            yield from observations(
                test,
                retained[n:],
                matched,
                (name, width, str(budget), "matched"),
                draw,
                targets,
            )
            if budget == 128:
                query = (
                    measured[n:]
                    + encode(first[n:], pools[n:])
                    + encode(second[n:], pools[n:])
                )
                pooled, a, b = groups(design.predict(full[:n], y, query), len(test))
                split = [(left + right) * 0.5 for left, right in zip(a, b, strict=True)]
                for rule, c, p, t in (
                    ("frozen_pool", retained[n:], pooled, targets),
                    ("frozen_half", first[n:], a, [t * 0.5 for t in targets]),
                    ("frozen_split", retained[n:], split, targets),
                ):
                    yield from observations(
                        test, c, p, (name, width, str(budget), rule), draw, t
                    )


def groups(predictions, size):
    if len(predictions) != 3 * size:
        raise ValueError("Expected pooled and two split predictions")
    return predictions[:size], predictions[size : 2 * size], predictions[2 * size :]


def run(fields, names):
    records, genes = [], []
    for held in sorted({f.donor for f in fields}):
        train = [f for f in fields if f.donor != held]
        orders = gene_orders(train)
        test = [f for f in fields if f.donor == held]
        arrays = [
            {key: f.counts[:, cols].toarray() for key, cols in orders.items()}
            for f in train + test
        ]
        caps = [count_cap(a.values()) for a in arrays]
        pools = [design.Map(replace(f, y=None)).pools for f in train + test]
        for name, cols in orders.items():
            genes.extend(
                (held, name, i, names.iloc[j, 0], names.iloc[j, 1])
                for i, j in enumerate(cols, 1)
            )
            for width in WIDTHS:
                records.extend(trial(train, test, name, width, arrays, caps, pools))
                print("Finished", held, name, width, flush=True)
    return pd.DataFrame(
        records,
        columns=[
            *KEYS,
            "held_out",
            "image",
            "draw",
            "expected",
            "retained",
            "nonzero",
            *panel,
        ],
    ), pd.DataFrame(
        genes, columns=["held_out", "selection", "position", "id", "symbol"]
    )


def metrics(frame):
    v = frame[panel]
    return frame[["expected", "retained", "nonzero"]].assign(
        median=v.median(axis=1),
        mean=v.mean(axis=1),
        weakest=v.idxmin(axis=1),
        minimum=v.min(axis=1),
    )


def summarize(frame):
    cols = ["expected", "retained", "nonzero", *panel]
    by_draw = frame.groupby([*KEYS, "held_out", "draw"])[cols].mean()
    donors = by_draw.groupby([*KEYS, "held_out"]).mean()
    overall = donors.groupby(KEYS).mean()
    draws = by_draw.groupby([*KEYS, "draw"]).mean()
    return {
        "summary": metrics(overall),
        "donors": metrics(donors),
        "targets": overall[panel],
        "draws": metrics(draws),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs/night/breadth"))
    args = parser.parse_args()
    frame, genes = run(*nr.load(args.data))
    tables = summarize(frame)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(args.out / (name + ".csv"), float_format="%.8f")
    genes.to_csv(args.out / "order.csv", index=False)
    print(
        tables["summary"]
        .reset_index()
        .query("readout in ['full','matched']")
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
