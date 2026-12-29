"""Verify the full visit search and forecast fingerprints before endpoint scoring."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_fate as fate
from . import night_horizon as h
from . import night_lineage as model
from . import night_teague as t
from . import night_visit as v

MODES = (*h.MODES, "complete")
KEYS = ["hour", "mode", "movie", "well", "marker", "units"]
SCOPES = ["all", "well1", "well2", *t.MARKERS]


def checked(folder, lock):
    outputs, views, runs, alt = v.freeze(folder)
    for name, df in outputs.items():
        if (lock / f"{name}.csv").read_text(encoding="utf-8") != v.csv(df):
            raise ValueError(f"Visit lock mismatch in {name}")
    return views, runs, alt


def evaluate(hour, run, terminal, stable, outcomes, modes=("current_cells",)):
    """Compare each pair of forecasts on identical scored cells within every field."""
    direct = h.attach(run.view.meta, h.descendants(terminal, hour))
    strict = h.attach(run.view.meta, h.descendants(terminal, hour, True))
    pred = np.stack(list(outcomes.values()), axis=1)
    rows = []
    for movie, group in run.view.meta.groupby("movie"):
        for mode in modes:
            roster = group[run.complete[group.index]] if mode == "complete" else group
            if mode == "same_cells":
                roster = group.loc[strict.matches.loc[group.index] > 0]
            truth, forecast = h.observations(
                mode,
                roster,
                strict if mode == "consecutive" else direct,
                pred,
                stable[movie],
            )
            valid = len(truth) >= 5 and (np.ptp(truth, axis=0) > 0).all()
            rho = (
                model.correlations(truth, forecast)
                if valid
                else np.full((len(outcomes), len(t.MARKERS)), np.nan)
            )
            for j, marker in enumerate(t.MARKERS):
                rows.append(
                    {
                        "hour": hour,
                        "mode": mode,
                        "movie": movie,
                        "well": group.well.iloc[0],
                        "marker": marker,
                        "units": len(truth),
                        **dict(zip(outcomes, rho[:, j], strict=True)),
                    }
                )
    return pd.DataFrame(rows)


def summarize(fields):
    """Each well and each marker receive equal weight, invalid fields propagate."""
    columns = [c for c in fields if c not in KEYS]
    rows = []
    for (hour, mode), group in fields.groupby(["hour", "mode"]):
        if (
            len(group) != 18
            or group.duplicated(["movie", "marker"]).any()
            or group.groupby("well").movie.nunique().to_dict() != {1: 3, 2: 3}
            or set(group.marker) != set(t.MARKERS)
            or group.groupby("movie").units.nunique().max() != 1
        ):
            raise ValueError("Incomplete field summary")
        for scope in SCOPES:
            if scope == "all":
                part = group
            elif scope.startswith("well"):
                part = group[group.well == int(scope[-1])]
            else:
                part = group[group.marker == scope]
            rows.append(
                {
                    "hour": hour,
                    "mode": mode,
                    "scope": scope,
                    "units": int(part.drop_duplicates("movie").units.sum()),
                    **part[columns].mean(skipna=False).to_dict(),
                }
            )
    return pd.DataFrame(rows)


def prior_forecasts(run):
    """Use the original source-date choices, fixed before the schedule search."""
    grid = pd.read_csv(v.REFERENCE / "selection.csv")
    chosen = grid[grid.selected].set_index("method")
    if set(chosen.index) != set(h.ARMS) or not chosen.index.is_unique:
        raise ValueError("Missing prior settings")
    return {
        arm: run.grid[arm][:, model.GRID.index((row.kernel, row.penalty))]
        for arm, row in chosen.iterrows()
    }


def reconcile(fields, source):
    """Require the original fields, marker counts, populations and baselines."""
    ref = pd.read_csv(v.REFERENCE / source)
    ref = ref[(ref["mode"] == "current_cells") & (ref.hour.isin(fields.hour))]
    new = fields[fields["mode"] == "current_cells"]

    def table(data):
        return data.set_index(KEYS)[list(h.ARMS)].sort_index()

    a, b = table(ref), table(new)
    if not a.index.equals(b.index) or not np.allclose(a, b, atol=5.1e-9, rtol=0):
        raise ValueError("Horizon populations or shared scores differ")


def decision(table, k):
    """Separate recovery of the dense gain from a benefit of optimizing visit times."""
    table = table.set_index("scope").loc[SCOPES]
    selected = table[f"selected{k}"]
    columns = ["tracking", "current", "ordered", f"selected{k}", f"even{k}"]
    if table[columns].isna().any().any():
        return {"recovery": "inconclusive", "timing": "inconclusive"}
    gain = selected - table[["tracking", "current"]].max(axis=1)
    wells = ["well1", "well2"]
    wins = int((gain.loc[list(t.MARKERS)] > 0).sum())
    dense = table.ordered["all"] - table.current["all"]
    vs_current = selected["all"] - table.current["all"]
    vs_ordered = selected["all"] - table.ordered["all"]
    timing = selected - table[f"even{k}"]
    better = timing["all"] >= 0.020 and (timing.loc[wells] > 0).all()
    good = (
        selected["all"] >= 0.30
        and gain["all"] >= 0.03
        and (gain.loc[wells] > 0).all()
        and wins >= 2
        and vs_ordered >= -0.02
        and vs_current >= 0.75 * dense
    )
    return {
        "rho": selected["all"],
        "vs_current": vs_current,
        "vs_tracking": selected["all"] - table.tracking["all"],
        "well1_margin": gain["well1"],
        "well2_margin": gain["well2"],
        "marker_wins": wins,
        "dense_gain": dense,
        "vs_ordered": vs_ordered,
        "fraction": vs_current / dense if dense >= 0.03 else np.nan,
        "recovery": "inconclusive" if dense < 0.03 else ("pass" if good else "miss"),
        "vs_even": timing["all"],
        "vs_even_well1": timing["well1"],
        "vs_even_well2": timing["well2"],
        "timing": "pass" if better else "miss",
    }


def decisions(curve, grid, tracking):
    rows = []
    for hour, table in curve[curve["mode"] == "current_cells"].groupby("hour"):
        for k in v.BUDGETS:
            rows.append({"hour": hour, "visits": k, **decision(table, k)})
    summary = pd.DataFrame(rows)
    main = summary[(summary.hour == v.ANCHOR) & (summary.visits == 5)].iloc[0]
    common = grid[grid.scope == "all"]
    if len(common) != len(model.GRID) or common.duplicated(["kernel", "penalty"]).any():
        raise ValueError("Missing common settings")
    fixed = curve[
        (curve.hour == v.ANCHOR)
        & (curve["mode"] == "fixed_families")
        & (curve.scope == "all")
    ].iloc[0]
    alt = tracking[tracking.scope == "all"].iloc[0]
    wins = int((common.selected5 > common.current).sum())
    gained = (
        fixed.selected5 > fixed.current and alt.selected5 > alt.current and wins >= 10
    )
    valid = np.isfinite(
        [fixed.selected5, fixed.current, alt.selected5, alt.current]
    ).all()
    valid = (
        valid
        and np.isfinite(common[["selected5", "current"]]).all().all()
        and main.recovery != "inconclusive"
    )
    return summary, pd.DataFrame(
        [
            {
                "hour": v.ANCHOR,
                "visits": 5,
                "recovery": main.recovery,
                "timing": main.timing,
                "fixed_gain": fixed.selected5 - fixed.current,
                "tracking_cohort_gain": alt.selected5 - alt.current,
                "grid_wins": wins,
                "settings": len(common),
                "robust": "inconclusive"
                if not valid
                else ("pass" if gained and main.recovery == "pass" else "miss"),
            }
        ]
    )


def omissions(fields):
    """Omit each field in turn, preserving equal weights for the two wells."""
    main = fields[(fields.hour == v.ANCHOR) & (fields["mode"] == "current_cells")]
    names = ["tracking", "current", "ordered", "even5", "selected5", "reassigned"]
    records = []
    for movie in sorted(main.movie.unique()):
        kept = main[main.movie != movie]
        means = kept.groupby("well")[names].mean()
        row = means.mean()
        records.append(
            {
                "omitted": movie,
                "units": kept.drop_duplicates("movie").units.sum(),
                **row.to_dict(),
                "vs_current": row.selected5 - row.current,
                "vs_ordered": row.selected5 - row.ordered,
                "vs_even": row.selected5 - row.even5,
                "vs_even_well1": means.loc[1, "selected5"] - means.loc[1, "even5"],
                "vs_even_well2": means.loc[2, "selected5"] - means.loc[2, "even5"],
            }
        )
    return pd.DataFrame(records)


def follow_up(run, terminal):
    """Separate a change in the forecast roster from a change in its descendants."""
    main = h.attach(run.view.meta, h.descendants(terminal, v.ANCHOR))
    strict = h.attach(run.view.meta, h.descendants(terminal, v.ANCHOR, True))
    if (strict.matches > main.matches).any():
        raise ValueError("Strict matches cannot exceed original matches")
    records = []
    for movie, part in run.view.meta.groupby("movie"):
        a = main.loc[part.index].matches
        b = strict.loc[part.index].matches
        records.append(
            {
                "movie": movie,
                "well": part.well.iloc[0],
                "scored": (a > 0).sum(),
                "any_continuous": (b > 0).sum(),
                "lost": ((a > 0) & (b == 0)).sum(),
                "fewer_descendants": ((a > b) & (b > 0)).sum(),
                "original_descendants": a.sum(),
                "same_cells_descendants": a[b > 0].sum(),
                "continuous_descendants": b.sum(),
            }
        )
    return pd.DataFrame(records)


def alternate_endpoints(folder, terminal):
    """Reapply the same lineage lookup to log ISL1/NANOG, DAPI and nuclear area."""
    if t.MARKERS != ("ISL1", "SOX2", "NANOG"):
        raise ValueError("Unexpected stain order")
    data = t._payload(folder, t.TEST)
    rows = []
    for j in range(t.FIELDS[t.TEST]):
        graph = t._graph(data, t.TEST, j + 1, t.FRAMES[t.TEST])
        mapping, known, markers = t._registration(data, graph)
        fixed = data[31 * t.FIELDS[t.TEST] + 4 + 11 * j]
        if not (markers[:, [0, 2]] > 0).all():
            raise ValueError("Nonpositive intensity would change the contrast cohort")
        values = np.column_stack(
            [
                np.log(markers[:, 0]) - np.log(markers[:, 2]),
                fixed.nucLevel[:, 0],
                fixed.nucArea,
            ]
        )
        # The generic descendant averaging code expects three columns. Their
        # temporary names are internal only, with the above meaning and order.
        rows.append(h.terminal_graph(graph, (mapping, known, values)))
    alt = pd.concat(rows, ignore_index=True)
    unchanged = [col for col in terminal if col not in t.MARKERS]
    if not alt[unchanged].equals(terminal[unchanged]):
        raise ValueError("The alternate markers changed terminal membership")
    return alt


def ratio_scores(run, terminal):
    """Post hoc scores using frozen prediction differences, with no refit."""
    direct = h.attach(run.view.meta, h.descendants(terminal, v.ANCHOR))
    strict = h.attach(run.view.meta, h.descendants(terminal, v.ANCHOR, True))
    names = [
        "tracking",
        "current",
        "ordered",
        "even5",
        "selected5",
        "direct5",
        "reassigned",
    ]
    contrasts = np.column_stack([fate.contrasts(run.forecasts[k])[:, 0] for k in names])
    records = []
    for movie, group in run.view.meta.groupby("movie"):
        for mode in ("current_cells", "same_cells", "consecutive"):
            observed = strict if mode == "consecutive" else direct
            roster = direct if mode == "current_cells" else strict
            kept = group.index[roster.matches.loc[group.index] > 0]
            q = observed.loc[kept, list(t.MARKERS)].to_numpy()
            p = contrasts[kept]
            if len(q) < 5 or (np.ptp(q, axis=0) == 0).any():
                raise ValueError("Insufficient contrast observations")
            ratio, dapi, area = q.T
            z = np.column_stack([dapi, area])
            scores = {
                "ratio": model.correlations(ratio[:, None], p[:, :, None])[:, 0],
                "dapi": model.correlations(dapi[:, None], p[:, :, None])[:, 0],
            }
            if len(q) >= 6:
                scores["adjusted"] = fate.partial(
                    np.broadcast_to(ratio[:, None], p.shape), p, z
                )
            else:
                scores["adjusted"] = np.full(len(names), np.nan)
            for endpoint, values in scores.items():
                records.append(
                    {
                        "mode": mode,
                        "metric": endpoint,
                        "movie": movie,
                        "well": group.well.iloc[0],
                        "units": len(kept),
                        **dict(zip(names, values, strict=True)),
                    }
                )
    fields = pd.DataFrame(records)
    rows = []
    for (mode, metric), sample in fields.groupby(["mode", "metric"]):
        for scope, part in [
            ("all", sample),
            ("well1", sample[sample.well == 1]),
            ("well2", sample[sample.well == 2]),
        ]:
            rows.append(
                {
                    "mode": mode,
                    "metric": metric,
                    "scope": scope,
                    "units": part.units.sum(),
                    **part[names].mean(skipna=False).to_dict(),
                }
            )
    return pd.DataFrame(rows), fields


def score(folder, lock=v.DEFAULT):
    views, runs, alt = checked(folder, lock)
    terminal = h.endpoints(folder, t.TEST)
    stable = h.fixed_families(views, terminal)
    fields = pd.concat(
        [
            evaluate(
                hour,
                run,
                terminal,
                stable,
                run.forecasts,
                (*MODES, "same_cells") if hour == v.ANCHOR else MODES,
            )
            for hour, run in runs.items()
        ],
        ignore_index=True,
    )
    reconcile(fields, "shared_fields.csv")
    curve = summarize(fields)
    run = runs[v.ANCHOR]
    prior = evaluate(v.ANCHOR, run, terminal, stable, prior_forecasts(run))
    reconcile(prior, "fields.csv")
    alternate = evaluate(v.ANCHOR, alt, terminal, stable, alt.forecasts)
    tracking = summarize(alternate)
    alternative_summary = []
    for j, (kernel, penalty) in enumerate(model.GRID):
        methods = {name: a[:, j] for name, a in run.grid.items()}
        tab = evaluate(v.ANCHOR, run, terminal, stable, methods)
        alternative_summary.append(
            summarize(tab).assign(kernel=kernel, penalty=penalty)
        )
    grid = pd.concat(alternative_summary, ignore_index=True)
    random = summarize(evaluate(v.ANCHOR, run, terminal, stable, run.random))
    random = (
        random.set_index("scope")[list(run.random)]
        .T.rename_axis("method")
        .reset_index()
    )
    schedules = pd.read_csv(lock / "schedules.csv")
    random = random.merge(
        schedules.loc[schedules.cutoff == v.ANCHOR, ["method", "hours"]],
        on="method",
        how="left",
        validate="one_to_one",
    )
    summary, robust = decisions(curve, grid, tracking)
    ratio, ratio_fields = ratio_scores(run, alternate_endpoints(folder, terminal))
    return {
        "curve": curve,
        "fields": fields,
        "grid": grid,
        "prior": summarize(prior),
        "random": random,
        "tracking": tracking,
        "tracking_fields": alternate,
        "decisions": summary,
        "robust": robust,
        "omissions": omissions(fields),
        "follow_up": follow_up(run, terminal),
        "ratio": ratio,
        "ratio_fields": ratio_fields,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=t.DEFAULT)
    parser.add_argument("--lock", type=Path, default=v.DEFAULT)
    parser.add_argument("--out", type=Path, default=Path("runs/night/visit-score"))
    args = parser.parse_args()
    output = score(args.data, args.lock)
    v.write(output, args.out)
    print(output["decisions"].round(4).to_string(index=False))
    print(output["robust"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
