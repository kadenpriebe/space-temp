"""Extend the graph search at the edge of its inner validation grid."""

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_graph as graph

CONFIGS = list(
    itertools.product(
        ("rank", "mixed"), (1, 2), ("long", "extended"), (0.10,), ("square", "corr")
    )
)
CHECKS = (80, 140, 220, 400, 700, 1100)
COLUMNS = ["held", "config", *graph.KEYS, "step", "inner", *graph.panel]
ORIGINAL = Path("results/night/graph/grid.csv")


def inner(job):
    donor, index = job
    rows = graph.source_task(
        [g for g in graph.FIELDS if g.donor != donor], index, CONFIGS, CHECKS
    )
    return [[donor, *r] for r in rows]


def confirm(grid, original):
    reference = original[
        original["range"].eq("long")
        & original.dropout.eq(0.1)
        & original.step.isin(CHECKS)
    ]
    subset = grid[grid["range"].eq("long") & grid.step.le(220)]
    keys = ["held", *graph.KEYS, "step"]
    cols = ["inner", *graph.panel]
    left = reference.set_index(keys)[cols].sort_index()
    right = subset.set_index(keys)[cols].sort_index()
    if (
        len(left) != 48
        or not left.index.equals(right.index)
        or not np.allclose(left.values, right.values, atol=1e-7, rtol=0)
    ):
        raise ValueError("Original development scores not reproduced")


def choose(grid):
    """Vary eligibility, never the source selection criterion."""
    parts = []
    for donor, source in grid.groupby("held"):
        if (
            len(source) != len(CONFIGS) * len(CHECKS)
            or source.duplicated(["config", "step"]).any()
        ):
            raise ValueError(f"Incomplete source grid for {donor}")
        for method, extend, more in [
            ("restricted", False, False),
            ("more_steps", False, True),
            ("farther", True, False),
            ("graph", True, True),
        ]:
            options = source
            if not extend:
                options = options[options["range"] == "long"]
            if not more:
                options = options[options.step <= 220]
            best = graph.choose(options).copy()
            best.insert(1, "method", method)
            parts.append(best)
    return pd.concat(parts, ignore_index=True)


def refit(job):
    donor, index, steps = job
    train = [g for g in graph.FIELDS if g.donor != donor]
    test = [(g.name, g.xy, g.x) for g in graph.FIELDS if g.donor == donor]
    return donor, index, graph.learn(train, test, CONFIGS[index], checks=steps)


def work(choice):
    tasks = [
        (d, int(i), sorted(set(g.step)))
        for (d, i), g in choice.groupby(["held", "config"])
    ]
    return sorted(
        tasks, key=lambda t: (CONFIGS[t[1]][2] == "extended", max(t[2])), reverse=True
    )


def resume_grid(path, jobs):
    """Only accept complete configurations from the same grid of source folds."""
    if path is None:
        return pd.DataFrame(columns=COLUMNS), jobs
    previous = pd.read_csv(path, float_precision="round_trip")
    if (
        list(previous.columns) != COLUMNS
        or previous.duplicated(["held", "config", "step"]).any()
    ):
        raise ValueError("Unexpected checkpoint layout")
    values = previous[["inner", *graph.panel]].to_numpy()
    if not np.isfinite(values).all() or (np.abs(values) > 1.0).any():
        raise ValueError("Invalid correlation")
    completed = set()
    for pair, group in previous.groupby(["held", "config"], dropna=False):
        if pair not in jobs or sorted(group.step) != list(CHECKS):
            raise ValueError("Unexpected or incomplete configuration")
        for row in group[graph.KEYS].itertuples(index=False, name=None):
            if row != CONFIGS[int(pair[1])]:
                raise ValueError("Changed configuration")
        completed.add(pair)
    return previous, [job for job in jobs if job not in completed]


def run(data, out, workers, resume=None):
    graph.init(data)
    donors = sorted({f.donor for f in graph.FIELDS})
    # Start long-running tasks early. Collect outputs in canonical configuration order.
    jobs = sorted(
        itertools.product(donors, range(len(CONFIGS))),
        key=lambda t: (CONFIGS[t[1]][2] == "extended", CONFIGS[t[1]][1]),
        reverse=True,
    )
    previous, remaining = resume_grid(resume, jobs)
    grid = previous.sort_values(["held", "config", "step"])
    if len(previous):
        print("Reusing", len(previous), "source checkpoint scores", flush=True)
    with ProcessPoolExecutor(
        max_workers=workers, initializer=graph.init, initargs=(data,)
    ) as pool:
        future = [pool.submit(inner, job) for job in remaining]
        rows = grid.values.tolist()
        for i, task in enumerate(as_completed(future), 1 + len(jobs) - len(remaining)):
            group = task.result()
            rows.extend(group)
            grid = pd.DataFrame(rows, columns=COLUMNS).sort_values(
                ["held", "config", "step"]
            )
            grid.to_csv(out / "grid.tmp", index=False, float_format="%.12g")
            (out / "grid.tmp").replace(out / "grid.partial")
            print(
                f"Selected source scores {i}/{len(jobs)} for {group[0][:2]}", flush=True
            )
        confirm(grid, pd.read_csv(ORIGINAL))
        grid.to_csv(out / "grid.csv", index=False, float_format="%.12g")
        (out / "grid.partial").unlink(missing_ok=True)
        chosen = choose(grid)
        chosen.to_csv(out / "choices.csv", index=False, float_format="%.12g")
        cache = {}
        jobs = work(chosen)
        future = [pool.submit(refit, job) for job in jobs]
        for i, task in enumerate(as_completed(future), 1):
            donor, index, pred = task.result()
            for step, values in pred.items():
                cache[donor, index, step] = values
            print(
                f"Refit {i}/{len(jobs)} for {donor}, configuration {index}", flush=True
            )
    scores = []
    for d in donors:
        solutions = {
            name: [cache[d, r.config, r.step] for r in group.itertuples()]
            for name, group in chosen[chosen.held.eq(d)].groupby("method")
        }
        scores.extend(graph.outer(graph.FIELDS, d, solutions))
    results = graph.tables(scores)
    for key, table in results.items():
        table.to_csv(out / (key + ".csv"), index=False, float_format="%.8f")
    print(results["summary"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/night/range"))
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument(
        "--resume", type=Path, help="Complete source configurations from this run"
    )
    args = p.parse_args()
    if args.jobs < 1:
        p.error("Use at least one worker")
    args.out.mkdir(parents=True, exist_ok=True)
    run(args.data, args.out, args.jobs, args.resume)


if __name__ == "__main__":
    main()
