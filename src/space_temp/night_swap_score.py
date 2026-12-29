"""Verify both swap and earlier visit forecasts, then score the hour 24 controls."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_horizon as h
from . import night_swap as s
from . import night_teague as t
from . import night_visit as v
from . import night_visit_score as visit

REPEAT = ("current_cells", "families", "same_cells", "consecutive")
CHECKS = ("families", "closer", "consecutive")


def checked(folder, lock):
    tables, run, matches = s.freeze(folder)
    for name, frame in tables.items():
        if (lock / f"{name}.csv").read_text(encoding="utf-8") != v.csv(frame):
            raise ValueError(f"Frozen swap {name} changed")
    return tables, run, matches


def verify_scores(fields, path=Path("results/night/visit-score/fields.csv")):
    """Match every previously scored field and marker for all repeated subgroups."""
    old = pd.read_csv(path)
    old = old[old.hour.eq(s.HOUR) & old["mode"].isin(REPEAT)]
    new = fields[fields["mode"].isin(REPEAT)].rename(
        columns={"selected5_original": "reassigned"}
    )

    def controls(df):
        return df.set_index(visit.KEYS)[list(s.PRIOR)].sort_index()

    a, b = controls(old), controls(new)
    if (
        len(a) != 18 * len(REPEAT)
        or not a.index.equals(b.index)
        or not np.allclose(a, b, atol=5.1e-9, rtol=0, equal_nan=True)
    ):
        raise ValueError("Earlier visit scores or scored populations changed")


def fields_and_balance(run, matches, terminal):
    # Reuse the visit scorer's boolean subgroup mechanism for the closer half.
    # This is independent of visit completeness. Fixed families are not used here.
    replay = replace(run, complete=matches.closer)
    meta = run.view.meta
    stable = dict.fromkeys(meta.movie)
    fields = visit.evaluate(
        s.HOUR, replay, terminal, stable, run.forecasts, (*REPEAT, "complete")
    )
    fields["mode"] = fields["mode"].replace({"complete": "closer"})
    verify_scores(fields)
    direct = h.attach(meta, h.descendants(terminal, s.HOUR))
    strict = h.attach(meta, h.descendants(terminal, s.HOUR, True))
    present = direct.matches.to_numpy() > 0
    if (strict.matches > direct.matches).any():
        raise ValueError("Continuous matches exceed original follow-up")
    balance = s.balance(
        meta,
        matches,
        {
            "scored": present,
            "closer_scored": present & matches.closer,
            "continuous": strict.matches.to_numpy() > 0,
        },
    )
    return fields, balance


def draw_names(model):
    return [f"{model}_{label}" for label in s.RANDOM]


def compact(table, keys):
    """Keep models separate. Summarize random scores only after averaging fields."""
    rows = []
    for model in s.HISTORIES:
        draws = table[draw_names(model)].to_numpy()
        quantiles = np.percentile(draws, [5, 50, 95], axis=1)
        rows.append(
            table[[*keys, "tracking", "current"]].assign(
                model=model,
                own=table[model],
                original=table[f"{model}_original"],
                local=table[f"{model}_local"],
                vs_current=table[model] - table.current,
                vs_local=table[model] - table[f"{model}_local"],
                random_p05=quantiles[0],
                random_median=quantiles[1],
                random_p95=quantiles[2],
            )
        )
    return pd.concat(rows, ignore_index=True)


def random_scores(summary):
    frames = []
    for name in s.HISTORIES:
        draws = summary.set_index(["mode", "scope"])[draw_names(name)]
        draws.columns = pd.Index(s.RANDOM, name="draw")
        frames.append(draws.stack(future_stack=True).rename(name).reset_index())
    return frames[0].merge(frames[1], on=["mode", "scope", "draw"], validate="1:1")


def omissions(fields):
    """One field removed, two wells still equally weighted."""
    main = fields[fields["mode"] == "current_cells"]
    columns = main.columns.difference(visit.KEYS)
    records = []
    for movie in sorted(main.movie.unique()):
        kept = main[main.movie != movie]
        means = [
            subset[columns].mean(skipna=False) for _, subset in kept.groupby("well")
        ]
        if len(means) != 2:
            raise ValueError("Need exactly two wells")
        records.append(
            {
                "omitted": movie,
                "units": kept.drop_duplicates("movie").units.sum(),
                **((means[0] + means[1]) / 2).to_dict(),
            }
        )
    return compact(pd.DataFrame(records), ["omitted", "units"])


def decision(group):
    main = group[group["mode"] == "current_cells"].set_index("scope")
    other = group[group.scope == "all"].set_index("mode").loc[list(CHECKS)]
    if set(main.index) != set(visit.SCOPES) or not main.index.is_unique:
        raise ValueError("Missing primary comparison")
    result = {}
    passed = True
    complete = True
    robust = True
    valid = True
    for key, minimum in [("vs_current", 0.030), ("vs_local", 0.020)]:
        change = main[key]
        wells = change.loc[["well1", "well2"]]
        markers = change.loc[list(t.MARKERS)]
        result[key] = change["all"]
        result[f"{key}_wells"] = int((wells > 0).sum())
        result[f"{key}_markers"] = int((markers > 0).sum())
        complete &= bool(np.isfinite(change).all())
        passed &= bool(
            change["all"] >= minimum and (wells > 0).all() and (markers > 0).sum() >= 2
        )
        for mode, value in other[key].items():
            result[f"{key}_{mode}"] = value
        valid &= bool(np.isfinite(other[key]).all())
        robust &= bool((other[key] > 0).all())
    result["primary"] = ("pass" if passed else "miss") if complete else "inconclusive"
    result["robust"] = (
        ("pass" if passed and robust else "miss")
        if complete and valid
        else "inconclusive"
    )
    return result


def score(folder, lock=s.LOCK):
    tables, run, matches = checked(folder, lock)
    terminal = h.endpoints(folder, t.TEST)
    fields, scored_balance = fields_and_balance(run, matches, terminal)
    raw_summary = visit.summarize(fields)
    summary = compact(raw_summary, ["mode", "scope", "units"])
    decisions = pd.DataFrame(
        [
            {"model": model, **decision(summary[summary.model == model])}
            for model in s.HISTORIES
        ]
    )
    return {
        **tables,
        "scored_balance": scored_balance,
        "fields": compact(fields, visit.KEYS),
        "summary": summary,
        "random": random_scores(raw_summary),
        "omissions": omissions(fields),
        "decisions": decisions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=t.DEFAULT)
    parser.add_argument("--out", type=Path, default=Path("runs/night/swap"))
    parser.add_argument("--lock", type=Path, default=s.LOCK)
    args = parser.parse_args()
    if args.out.resolve() == args.lock.resolve():
        raise ValueError("Use a separate output directory")
    tables = score(args.data, args.lock)
    v.write(tables, args.out)
    print(tables["decisions"].to_string(index=False))
    summary = tables["summary"]
    print(summary[summary.scope == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
