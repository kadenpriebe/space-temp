"""Post hoc sensitivity to which family members contribute to the Burst endpoint."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_burst as burst
from . import night_burst_score as scoring
from . import night_horizon as h
from . import night_slots as s
from . import night_teague as t
from . import night_visit as v

MODELS = ("direct5", "burst_direct", "current", "selected5", "burst_summary")
REFERENCE = Path("results/night/burst-score/fields.csv")
KEYS = ["mode", "movie", "well", "method"]
THRESHOLD = 0.75


def members(meta, families, terminal, strict):
    """Score each locked family. Only registered descendants have marker ranks."""
    outcomes = h.attach(meta, h.descendants(terminal, 24, strict))
    rank = outcomes.ISL1
    if (
        not rank.notna().equals(outcomes.matches.gt(0))
        or not rank.dropna().between(0, 1).all()
    ):
        raise ValueError("Inconsistent descendant ranks or counts")
    observations = meta[s.KEY].assign(
        rank=rank, descendants=outcomes.matches, weighted=rank * outcomes.matches
    )
    stats = observations.groupby(s.KEY, as_index=False).agg(
        eligible=("rank", "size"),
        observed=("rank", "count"),
        descendants=("descendants", "sum"),
        mean=("rank", "mean"),
        total=("rank", "sum"),
        weighted=("weighted", "sum"),
    )
    if len(stats) != len(families):
        raise ValueError("Mismatch in family roster")
    picks = families[[*s.KEY, "size", *(f"pick_{m}" for m in MODELS)]]
    table = picks.merge(stats, on=s.KEY, how="left", validate="one_to_one")
    if not table.eligible.eq(table["size"]).all():
        raise ValueError("Changed family membership")
    n = table.movie.map(terminal.groupby("movie").registered.sum())
    if n.isna().any() or (n <= 0).any():
        raise ValueError("Missing field reference population")

    # The reference includes all registered terminal cells even in the strict replay.
    mean = table["mean"]
    missing = table.eligible - table.observed
    table["lost"] = table.observed.eq(0)
    table["partial"] = table.observed.gt(0) & missing.gt(0)
    table["complete"] = missing.eq(0)
    table["hits"] = mean.ge(THRESHOLD)
    table["strict_hits"] = mean.ge(0.85)
    table["partial_hits"] = table.hits & table.partial
    table["complete_hits"] = table.hits & table.complete
    table["pooled_hits"] = (
        table.weighted.ge(THRESHOLD * table.descendants) & ~table.lost
    )
    table["n_plus_one_hits"] = (mean * n / (n + 1)).ge(THRESHOLD)

    # Unknown members of a partially observed family can have ranks in [0, 1].
    # A family with no endpoint still costs its slot and contributes zero.
    table["min_hits"] = table.total.ge(THRESHOLD * table.eligible)
    table["max_hits"] = (table.total + missing).ge(
        THRESHOLD * table.eligible
    ) & ~table.lost
    return table


def counts(frame):
    cols = [
        "eligible",
        "observed",
        "descendants",
        "lost",
        "partial",
        "complete",
        "hits",
        "strict_hits",
        "partial_hits",
        "complete_hits",
        "pooled_hits",
        "n_plus_one_hits",
        "min_hits",
        "max_hits",
    ]
    return {"families": len(frame), **frame[cols].sum().astype(int).to_dict()}


def comparison(frame, chosen, baseline):
    """Shared families must have the same unknown outcomes in both arms."""
    new = frame[chosen & ~baseline]
    old = frame[baseline & ~chosen]
    return {
        "shared": int((chosen & baseline).sum()),
        "added_hits": int(new.hits.sum()),
        "foregone_hits": int(old.hits.sum()),
        "gain": int(new.hits.sum() - old.hits.sum()),
        "complete_gain": int(new.complete_hits.sum() - old.complete_hits.sum()),
        "pooled_gain": int(new.pooled_hits.sum() - old.pooled_hits.sum()),
        "n_plus_one_gain": int(new.n_plus_one_hits.sum() - old.n_plus_one_hits.sum()),
        "min_gain": int(new.min_hits.sum() - old.max_hits.sum()),
        "max_gain": int(new.max_hits.sum() - old.min_hits.sum()),
    }


def validate(fields, reference=REFERENCE):
    saved = pd.read_csv(reference)
    saved = saved[saved.method.isin(MODELS)]

    def controls(rows):
        return rows.set_index(KEYS)[["hits", "strict_hits", "lost"]].sort_index()

    if (
        len(fields) != 2 * 6 * len(MODELS)
        or fields.duplicated(KEYS).any()
        or not controls(fields).equals(controls(saved))
    ):
        raise ValueError("Original Burst outcomes changed")


def analyze(by_mode):
    coverage, fields, contrasts = [], [], []
    for mode, table in by_mode.items():
        for (movie, well), part in table.groupby(["movie", "well"]):
            key = {"mode": mode, "movie": movie, "well": well}
            coverage.append({**key, **counts(part)})
            chosen = {}
            for name in MODELS:
                order = part["pick_" + name].to_numpy()
                if len(part) < 3 or not np.array_equal(
                    np.sort(order), np.arange(1, len(part) + 1)
                ):
                    raise ValueError("Invalid field selection")
                chosen[name] = order <= 3
                fields.append({**key, "method": name, **counts(part[chosen[name]])})
            for name in MODELS[1:]:
                contrasts.append(
                    {
                        **key,
                        "against": name,
                        **comparison(part, chosen["direct5"], chosen[name]),
                    }
                )

    def collapse(records, key):
        frame = pd.DataFrame(records).drop(columns="movie")
        totals = frame.drop(columns="well").groupby(["mode", key], as_index=False).sum()
        wells = frame.groupby(["mode", key, "well"], as_index=False).sum()
        wells["scope"] = "well" + wells.pop("well").astype(str)
        return pd.concat(
            [
                totals.assign(scope="all"),
                wells,
            ],
            ignore_index=True,
        )

    return {
        "coverage": pd.DataFrame(coverage),
        "fields": pd.DataFrame(fields),
        "summary": collapse(fields, "method"),
        "comparisons": collapse(contrasts, "against"),
    }


def run(folder):
    tables, replay, families = burst.freeze(folder)
    scoring.verify(tables, burst.LOCK)
    terminal = h.endpoints(folder, t.TEST)
    outputs = analyze(
        {
            mode: members(replay.view.meta, families, terminal, mode == "consecutive")
            for mode in ("current_cells", "consecutive")
        }
    )
    validate(outputs["fields"])
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=t.DEFAULT)
    parser.add_argument("--out", type=Path, default=Path("runs/night/members"))
    args = parser.parse_args()
    tables = run(args.data)
    v.write(tables, args.out)
    summary = tables["summary"]
    print(summary[summary.scope == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
