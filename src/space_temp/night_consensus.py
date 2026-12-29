"""Estimate how much to trust a graph model at each spot from its own disagreement."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_graph as graph
from . import night_range as search
from . import night_stack as stack
from .transfer import panel, ranks

PRIMARY = "consensus"
ROOT = Path("results/night")


def mix(prior, members):
    """Use only predicted ranks, never test outcomes, to form the maps."""
    x = np.asarray(members)
    if (
        prior.ndim != 2
        or x.shape != (5, *prior.shape)
        or not np.isfinite(prior).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected a stack map and five complete graph maps")
    # Each of the five graph maps averages three centered midrank vectors.
    # Retain the original floating mean for reproducing the archived graph.
    n = len(prior)
    pooled = x.mean(axis=0)
    raw = 6 * n * x
    if not np.allclose(raw, np.rint(raw), rtol=0, atol=1e-7):
        raise ValueError("Expected three rank votes per graph setting")
    votes = np.rint(raw).astype(np.int64)
    total = votes.sum(axis=0)
    variance = 5 * (votes**2).sum(axis=0) - total**2
    disagreement = ranks(variance) + 0.5
    # Shared denominators keep equal variances and equal blend scores tied.
    weight = np.rint((0.75 - 0.5 * disagreement) * 4 * n).astype(np.int64)
    a, b = (np.rint(2 * n * ranks(m)).astype(np.int64) for m in (prior, total))

    def combine(w):
        return (w * b + (4 * n - w) * a) / (8 * n * n)

    original_weight = 0.75 - 0.5 * (ranks(x.std(axis=0)) + 0.5)
    return {
        "stack": prior,
        "graph": pooled,
        "graph_midrank": total,
        "equal": combine(2 * n),
        PRIMARY: combine(weight),
        "reverse": combine(4 * n - weight),
        "shuffled": combine(np.random.default_rng(1051).permutation(weight, axis=0)),
        "floating": original_weight * ranks(pooled)
        + (1 - original_weight) * ranks(prior),
        "floating_equal": 0.5 * (ranks(prior) + ranks(pooled)),
    }, disagreement


def source_choices(root):
    grid = pd.read_csv(root / "range/grid.csv")
    choice = search.choose(grid)
    old = pd.read_csv(root / "range/choices.csv")
    cols = ["held", "method", "config", "step"]
    if not choice[cols].reset_index(drop=True).equals(old[cols]):
        raise ValueError("Source selection changed")
    return choice.loc[choice.method == "graph", ["held", "config", "step"]]


def predict(fields, choices, cache, reverse):
    snapshots = {}
    expected = pd.read_csv(ROOT / "stack/predictions.csv")
    frozen = (
        expected[expected.model == stack.PRIMARY].set_index(["held", "field"]).sha256
    )
    for donor in ["D", "A+B"] if reverse else ["A+B", "D"]:
        train = [f for f in fields if f.donor != donor]
        queries = [(f.name, f.xy, f.x) for f in fields if f.donor == donor]
        prior = stack.forecast(fields, donor, cache)[0]
        for name, table in prior.items():
            if (
                stack.pair.fingerprint(table[stack.PRIMARY])
                != frozen.loc[(donor, name)]
            ):
                raise ValueError("Published stack ranking changed")
        print(donor, "stack verified", flush=True)
        options = choices[choices.held == donor]
        models = {}
        for opt in (options.iloc[::-1] if reverse else options).itertuples():
            pred = graph.learn(
                train, queries, search.CONFIGS[opt.config], checks=[opt.step]
            )
            models[opt.config] = pred[opt.step]
            print(donor, "graph", opt.config, opt.step, flush=True)
        for i, (name, _, _) in enumerate(queries):
            members = [models[c][i] for c in options.config]
            scores, variance = mix(prior[name][stack.PRIMARY], members)
            scores["original"] = prior[name]["original"]
            snapshots[name] = scores, variance
    return snapshots


def agreement(frame, estimates, percentile):
    """Within each quartile, compare absolute percentile errors at the same spots."""
    truth = ranks(frame.y)
    errors = {name: np.abs(ranks(z) - truth) for name, z in estimates.items()}
    for j, target in enumerate(panel):
        for band in range(4):
            keep = (4 * percentile[:, j]).astype(int) == band
            if not keep.any():
                raise ValueError("An empty disagreement quartile")
            yield {
                "held": frame.donor,
                "field": frame.name,
                "marker": target,
                "quartile": band + 1,
                "spots": keep.sum(),
                **{name: values[keep, j].mean() for name, values in errors.items()},
            }


def verify(donors):
    for method, folder, previous in [
        ("graph", "range", "graph"),
        ("stack", "stack", stack.PRIMARY),
        ("original", "stack", "original"),
    ]:
        old = pd.read_csv(ROOT / folder / "donors.csv")

        def extract(df, key):
            return (
                df[df.method == key]
                .set_index(["held", "marker"])[["rho", "within_tile"]]
                .sort_index()
            )

        a, b = extract(donors, method), extract(old, previous)
        if (
            not a.index.equals(b.index)
            or len(a) != 16
            or not np.allclose(a, b, rtol=0, atol=5.1e-9)
        ):
            raise ValueError("A published map score changed")


def summarize(tables):
    summary = tables["summary"].rename(columns={"rho": "overall"}).set_index("method")
    medians = tables["medians"].pivot(index="method", columns="held", values="rho")
    summary = summary.join(medians)
    main = summary.loc[PRIMARY]
    goal = (
        main.overall >= 0.72107289
        and main["A+B"] > 0.69675092
        and main["D"] > 0.73878662
    )
    delta = summary.loc[["equal", "shuffled"]].rsub(main)
    helps = (delta.overall >= 0.002).all() and (delta[["A+B", "D"]] > 0).all().all()
    return summary.reset_index(), pd.DataFrame(
        [
            {
                "goal": goal,
                "weighting": helps,
                "gain_equal": delta.loc["equal", "overall"],
                "gain_shuffled": delta.loc["shuffled", "overall"],
            }
        ]
    )


def score(fields, forecasts):
    rows, quartiles, hashes = [], [], []
    for f in fields:
        estimates, uncertainty = forecasts[f.name]
        block = graph.tile.tiles(f.xy)
        quartiles.extend(agreement(f, estimates, uncertainty))
        for method, pred in estimates.items():
            hashes.append(
                {
                    "held": f.donor,
                    "field": f.name,
                    "method": method,
                    "sha256": stack.pair.fingerprint(pred),
                }
            )
            for j, target in enumerate(panel):
                rho = graph.tile.score(pred[:, j], f.y[:, j], None)
                local = graph.tile.score(pred[:, j], f.y[:, j], block)
                rows.append((f.donor, f.name, method, target, rho, local))
    tables = graph.tables(rows)
    verify(tables["donors"])
    tables["summary"], tables["decision"] = summarize(tables)
    detail = pd.DataFrame(quartiles)
    value_cols = list(estimates)
    means = (
        detail.groupby(["held", "marker", "quartile"])[value_cols]
        .mean()
        .groupby("quartile")
        .mean()
    )
    tables.update(
        errors=detail, quartiles=means.reset_index(), predictions=pd.DataFrame(hashes)
    )
    return tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/night/consensus"))
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    graph.torch.set_num_threads(1)
    graph.torch.use_deterministic_algorithms(True)
    fields = stack.pair.load(args.data)
    with tempfile.TemporaryDirectory(prefix="night-consensus-") as tmp:
        forecasts = predict(fields, source_choices(ROOT), Path(tmp), args.reverse)
    tables = score(fields, forecasts)
    args.out.mkdir(parents=True, exist_ok=True)
    for key, frame in tables.items():
        frame.to_csv(args.out / (key + ".csv"), index=False, float_format="%.8f")
    print(tables["summary"].to_string(index=False))


if __name__ == "__main__":
    main()
