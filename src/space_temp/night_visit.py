"""Select sparse SMAD4 schedules on the first date and freeze later predictions."""

import argparse
import hashlib
import itertools
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.stats import rankdata

from . import night_horizon as h
from . import night_lineage as model
from . import night_teague as t

HOURS = (12, 18, 24, 30)
ANCHOR = 24
BUDGETS = (2, 3, 4, 5)
PARTS = 12
SETTING = ("mixed", 0.001)
SHARED = model.GRID.index(SETTING)
RANDOM_SEED = 24813
RANDOM_N = 32
REFERENCE = Path("results/night/horizon")
DEFAULT = Path("results/night/visit")


@dataclass(frozen=True)
class Panel:
    view: h.View
    prior: np.ndarray

    @property
    def fields(self):
        return self.view.meta.movie.to_numpy()

    @property
    def current(self):
        return self.view.x[h.CURRENT].to_numpy()


@dataclass(frozen=True)
class Examples:
    index: np.ndarray
    truth: np.ndarray
    fields: np.ndarray


def examples(views, terminal):
    return {
        hour: Examples(x.index.to_numpy(), y, fields)
        for hour, (x, y, fields) in h.training(views, terminal).items()
    }


def candidates(k):
    if k not in BUDGETS:
        raise ValueError("Expected 2 to 5 visits including the current image")
    return list(itertools.combinations(range(PARTS), k - 1))


def even(k):
    if k not in BUDGETS:
        raise ValueError("Invalid visit count")
    return tuple(range(0, PARTS, PARTS // (k - 1)))


def ticks(hour, slots, shift=0):
    """Earlier frame offsets from the time origin. The current frame stays fixed."""
    a = np.asarray(slots)
    n = 6 * hour
    if (
        hour not in HOURS
        or n % PARTS
        or not 1 <= len(a) <= 4
        or not np.issubdtype(a.dtype, np.integer)
        or a[0] < 0
        or a[-1] >= PARTS
        or (np.diff(a) <= 0).any()
        or shift not in (-3, 0, 3)
    ):
        raise ValueError("Invalid earlier visits")
    return np.clip(a * (n // PARTS) + shift, 0, n - 1)


def times(hour, slots, shift=0):
    offsets = [*ticks(hour, slots, shift), 6 * hour]
    return " ".join(f"{v / 6:g}" for v in offsets)


def panel(graphs, view, hour):
    """Look up measured values at the exact ancestral frames. No gap filling."""
    if not view.meta.index.equals(pd.RangeIndex(len(view.meta))):
        raise ValueError("Need a contiguous cutoff roster")
    prior = np.full((len(view.meta), 6 * hour), np.nan)
    checked = np.zeros(len(view.meta), dtype=int)
    for graph in graphs:
        g = h.truncate(graph, h.cutoff(hour))
        group = view.meta[view.meta.movie == g.movie]
        nodes = h.ancestry(g)[group.cell.to_numpy() - 1]
        if not np.array_equal(
            g.cell_id[nodes[:, -1]], group.cell
        ) or not np.array_equal(g.cell_id[nodes[:, 0]], group.root):
            raise ValueError("Ancestry or cutoff order changed")
        values = np.concatenate(g.all_cells)[:, 0]
        observed = (nodes >= 0) & np.isfinite(values[nodes])
        prior[group.index] = np.where(observed, values[nodes], np.nan)[:, :-1]
        checked[group.index] += 1
    if not (checked == 1).all():
        raise ValueError("Missing or duplicate input rows")
    return Panel(view, prior)


def hide_reporter(g, allowed, value):
    """Remove earlier reporter information, preserving tracking channels."""
    frames = []
    for frame, raw in enumerate(g.all_cells, start=1):
        if frame < g.cutoff and frame - h.START not in allowed:
            raw = raw.copy()
            raw[:, [0, 10, 11]] = value
        frames.append(raw)
    return replace(g, all_cells=tuple(frames))


def tracking_panel(graphs, erase=None):
    """Reapply the original coverage rule to tracking nodes, never to past SMAD4."""
    fields, prefixes = [], []
    for graph in graphs:
        g = h.truncate(graph, h.cutoff(ANCHOR))
        if erase is not None:
            g = hide_reporter(g, erase, np.nan)
        prefixes.append(g)
        # The horizon eligibility function checks finite reporter values.
        # A finite placeholder at every earlier node makes this a tracking check.
        skeleton = hide_reporter(g, (), 0.0)
        field = h.summarize(
            skeleton, [h.context(frame) for frame in skeleton.all_cells]
        )
        fields.append(field)
    meta = pd.concat([f.meta for f in fields], ignore_index=True)
    meta["donor"] += meta.index.to_numpy() - meta.groupby("movie").cumcount().to_numpy()
    # Discard all earlier placeholder summaries before feature construction.
    features = pd.concat([f.x[h.CURRENT] for f in fields], ignore_index=True)
    return panel(prefixes, h.View(meta, features), ANCHOR)


def interpolation(offsets, n):
    """Weights for the global and quarter means of a piecewise-linear trace."""
    offsets = np.asarray(offsets, dtype=int)
    if (
        n % 4
        or len(offsets) == 0
        or (np.diff(offsets) <= 0).any()
        or offsets[0] < 0
        or offsets[-1] >= n
    ):
        raise ValueError("Invalid time grid")
    weights = np.stack(
        [np.interp(np.arange(n), offsets, v) for v in np.eye(len(offsets))], axis=1
    )
    return np.vstack([weights.mean(0), weights.reshape(4, n // 4, -1).mean(1)])


def fill_by_time(x):
    """Within a single field, use only that visit's measured cells for imputation."""
    x = x.copy()
    for j in range(x.shape[1]):
        keep = np.isfinite(x[:, j])
        if not keep.all():
            x[~keep, j] = np.median(x[keep, j]) if keep.any() else 0.0
    return x


def sparse(batch, offsets, direct=False):
    """Append either the measured values in order or five interpolated summaries."""
    raw = batch.prior[:, offsets]
    matrix = None if direct else interpolation(offsets, batch.prior.shape[1])
    code = np.empty((len(raw), raw.shape[1] if direct else 5))
    for group in np.unique(batch.fields):
        keep = batch.fields == group
        values = fill_by_time(raw[keep])
        x = values if direct else values @ matrix.T
        code[keep] = rankdata(x, axis=0) / (len(x) + 1)
    return np.column_stack([batch.current, code])


def erased_check(graphs, original, offsets):
    """Rebuild roster and features with every unscheduled earlier SMAD4 hidden."""
    erased = tracking_panel(graphs, erase=set(offsets))
    if not original.view.meta.equals(erased.view.meta) or not np.array_equal(
        sparse(original, offsets), sparse(erased, offsets)
    ):
        raise ValueError("Unscheduled earlier signal changed a sparse forecast input")


def shared(x, y, fields, query):
    """Solve just the pre-existing shared setting during the 793-schedule search."""
    if not len(x) or not (len(x) == len(y) == len(fields)):
        raise ValueError("Invalid source dimensions")
    _, group, n = np.unique(fields, return_inverse=True, return_counts=True)
    weights = 1 / (len(n) * n[group])
    root = np.sqrt(weights)
    mu = weights @ y
    data = (np.vstack([x, query]) - 0.5) * np.sqrt(12)
    linear = data @ data[: len(x)].T / data.shape[1]
    d = (data * data).mean(1)
    kernel = (linear + np.exp(linear - 0.5 * (d[:, None] + d[None, : len(x)]))) / 2
    mean = kernel @ weights
    centered = kernel - mean[:, None] - mean[None, : len(x)] + weights @ mean[: len(x)]
    gram = centered[: len(x)] * root[:, None] * root[None, :]
    gram += SETTING[1] * np.eye(len(x))
    coeff = solve(gram, root[:, None] * (y - mu), assume_a="pos")
    return centered[len(x) :] @ (root[:, None] * coeff) + mu


def validate(features, labels):
    """Full field rotation and four nested rotations. A held-out field never fits."""
    x = features[labels.index]
    groups = np.unique(labels.fields)
    if len(groups) != 4 or not all(g.startswith(t.TRAIN + "_") for g in groups):
        raise ValueError("Schedule choice needs the four training fields")
    full = np.empty((4, 3))
    nested = np.zeros(4)
    for k, movie in enumerate(groups):
        held = labels.fields == movie
        for j, outer in enumerate(groups):
            # j==k is the ordinary validation fold. j!=k also excludes outer.
            train = ~held & (labels.fields != outer)
            fit = shared(x[train], labels.truth[train], labels.fields[train], x[held])
            rho = model.correlations(labels.truth[held], fit)
            if j == k:
                full[k] = rho
            else:
                nested[j] += rho.mean() / 3
    return full, nested


def select(batch, labels):
    """Enumerate in lexicographic order. No held-date predictors or targets."""
    if set(batch.view.meta.date) != {t.TRAIN} or batch.prior.shape[1] != 6 * ANCHOR:
        raise ValueError("Use only the hour-24 training roster")
    groups = np.unique(labels.fields)
    if not np.array_equal(batch.fields[labels.index], labels.fields):
        raise ValueError("Unaligned source fields")
    dense, _ = validate(batch.view.x[h.ORDERED].to_numpy(), labels)
    current, _ = validate(batch.current, labels)
    plans, records, rotations = {}, [], []
    for k in BUDGETS:
        schedules = candidates(k)
        scores = [
            validate(sparse(batch, ticks(ANCHOR, slots)), labels) for slots in schedules
        ]
        full, nested = [np.stack(a) for a in zip(*scores, strict=True)]
        avg = full.mean(axis=(1, 2))
        winner = int(np.argmax(avg))
        plans[k] = schedules[winner]
        for i, slots in enumerate(schedules):
            records.append(
                {
                    "visits": k,
                    "hours": times(ANCHOR, slots),
                    "selected": i == winner,
                    "validation": avg[i],
                    **dict(zip(groups, full[i].mean(axis=1), strict=True)),
                    **dict(zip(t.MARKERS, full[i].mean(axis=0), strict=True)),
                }
            )
        for j, field in enumerate(groups):
            best = int(np.argmax(nested[:, j]))
            rotations.append(
                {
                    "visits": k,
                    "excluded": field,
                    "hours": times(ANCHOR, schedules[best]),
                    "inner_validation": nested[best, j],
                    "outer_rho": full[best, j].mean(),
                    "even": full[schedules.index(even(k)), j].mean(),
                    "current": current[j].mean(),
                    "ordered": dense[j].mean(),
                }
            )
    return plans, pd.DataFrame(records), pd.DataFrame(rotations)


@dataclass(frozen=True)
class Replay:
    view: h.View
    forecasts: dict
    grid: dict
    random: dict
    complete: np.ndarray


def random_schedules():
    choices = candidates(5)
    which = np.random.default_rng(RANDOM_SEED).choice(
        len(choices), RANDOM_N, replace=False
    )
    return {f"random_{i:02d}": choices[j] for i, j in enumerate(which)}


def schedules(plans, hour):
    result = {}
    for k in BUDGETS:
        result[f"selected{k}"] = (plans[k], 0)
        result[f"even{k}"] = (even(k), 0)
    result["earlier"] = (plans[5], -3)
    result["later"] = (plans[5], 3)
    if hour == ANCHOR:
        result.update({name: (v, 0) for name, v in random_schedules().items()})
    return result


def complete(batch, plans, hour):
    union = np.unique(
        np.concatenate(
            [ticks(hour, slots) for k in BUDGETS for slots in (plans[k], even(k))]
        )
    )
    return np.isfinite(batch.prior[:, union]).all(axis=1)


def availability(batch, plans, hour, cohort):
    """Coverage among all cutoff cells, including those without later labels."""
    schedule = schedules(plans, hour)
    for movie, part in batch.view.meta.groupby("movie"):
        rows = part.index
        for key, (slots, shift) in schedule.items():
            if key.startswith("random") or (
                cohort == "tracking" and key not in ("selected5", "even5")
            ):
                continue
            raw = batch.prior[rows][:, ticks(hour, slots, shift)]
            missing = ~np.isfinite(raw)
            yield {
                "cohort": cohort,
                "hour": hour,
                "movie": movie,
                "method": key,
                "eligible": len(part),
                "earlier_readings": raw.size,
                "missing": int(missing.sum()),
                "any_missing": int(missing.any(axis=1).sum()),
                "empty_visits": int(missing.all(axis=0).sum()),
            }


def simulate(source, target, labels, plans, hour, alternative=False):
    """Generate one forecast for every eligible cell before endpoint resolution."""
    if (
        set(source.view.meta.date) != {t.TRAIN}
        or set(target.view.meta.date) != {t.TEST}
        or not np.array_equal(source.fields[labels.index], labels.fields)
        or source.prior.shape[1] != 6 * hour
        or target.prior.shape[1] != 6 * hour
        or alternative
        and hour != ANCHOR
    ):
        raise ValueError("Wrong training date, field, or forecast window")
    forecasts, grid, random = {}, {}, {}
    batches = (source, target)
    n = len(target.prior)

    def fit(name, train, query):
        x, y, fields = train[labels.index], labels.truth, labels.fields
        if name.startswith("random_"):
            random[name] = shared(x, y, fields, query)
            return
        if name == "selected5" and not alternative:
            meta = target.view.meta
            donor = meta.donor.to_numpy()
            if (
                not np.array_equal(meta.movie.to_numpy()[donor], target.fields)
                or (meta.root.to_numpy()[donor] == meta.root.to_numpy()).any()
            ):
                raise ValueError("Invalid earlier-history assignment")
            # Reuse the identical fit and change only the earlier five summaries.
            control = query.copy()
            control[:, -5:] = query[donor, -5:]
            query = np.vstack([query, control])
        estimates = model.grid(x, y, fields, query)
        if hour == ANCHOR and not alternative:
            grid[name] = estimates[:n]
        forecasts[name] = estimates[:n, SHARED]
        if len(query) > n:
            forecasts["reassigned"] = estimates[n:, SHARED]

    for name, cols in h.ARMS.items():
        if alternative and name not in ("tracking", "current"):
            continue
        fit(name, *(b.view.x[cols].to_numpy() for b in batches))
    fit(
        "padded",
        *(np.pad(b.current, ((0, 0), (0, 5)), constant_values=0.5) for b in batches),
    )
    for name, (slots, shift) in schedules(plans, hour).items():
        if alternative and name not in ("selected5", "even5"):
            continue
        offsets = ticks(hour, slots, shift)
        fit(name, *(sparse(b, offsets) for b in batches))
        if name.startswith("selected"):
            fit(
                f"direct{len(slots) + 1}",
                *(sparse(b, offsets, direct=True) for b in batches),
            )
    if not alternative:
        for b in batches:
            direct = sparse(b, ticks(hour, even(5)), direct=True)
            if not np.array_equal(direct, b.view.x[h.ARMS["five"]].to_numpy()):
                raise ValueError("Raw evenly spaced inputs disagree with horizon")
    return Replay(
        target.view,
        forecasts,
        grid,
        random,
        np.ones(n, dtype=bool) if alternative else complete(target, plans, hour),
    )


def fingerprints(run, hour, cohort):
    meta = run.view.meta[["movie", "well", "cell", "root"]].copy()
    meta["complete"] = run.complete
    if meta.duplicated(["movie", "cell"]).any():
        raise ValueError("Duplicate forecast cell")
    for group, block in [
        ("main", run.forecasts),
        ("grid", run.grid),
        ("random", run.random),
    ]:
        for method, pred in block.items():
            if len(pred) != len(meta) or not np.isfinite(pred).all():
                raise ValueError("Missing or invalid predictions")
            values = pd.DataFrame(pred.reshape(len(meta), -1))
            joined = pd.concat([meta.reset_index(drop=True), values], axis=1)
            text = joined.to_csv(index=False, float_format="%.8f", lineterminator="\n")
            yield {
                "hour": hour,
                "cohort": cohort,
                "block": group,
                "method": method,
                "forecasts": len(pred),
                "settings": values.shape[1] // len(t.MARKERS),
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
            }


def freeze(folder):
    """Return public round-trip records and in-memory forecasts, without test labels."""
    source_views = h.inputs(folder, t.TRAIN)
    source_terminal = h.endpoints(folder, t.TRAIN)
    labels = examples(source_views, source_terminal)
    source_graphs = t.graphs(folder, t.TRAIN)
    sources = {j: panel(source_graphs, source_views[j], j) for j in HOURS}
    plans, validations, nested = select(sources[ANCHOR], labels[ANCHOR])
    # No held-date input is needed for the entire schedule search.
    target_views = h.inputs(folder, t.TEST)
    target_graphs = t.graphs(folder, t.TEST)
    targets = {j: panel(target_graphs, target_views[j], j) for j in HOURS}
    runs, visits, locks, coverage = {}, {}, [], []
    for hour in HOURS:
        runs[hour] = simulate(sources[hour], targets[hour], labels[hour], plans, hour)
        locks.extend(fingerprints(runs[hour], hour, "original"))
        for name, (slots, shift) in schedules(plans, hour).items():
            visits[(hour, name)] = {
                "cutoff": hour,
                "method": name,
                "visits": len(slots) + 1,
                "hours": times(hour, slots, shift),
            }
        for batch in (sources[hour], targets[hour]):
            coverage.extend(availability(batch, plans, hour, "original"))
    first, second = tracking_panel(source_graphs), tracking_panel(target_graphs)
    for graphs, batch in [(source_graphs, first), (target_graphs, second)]:
        coverage.extend(availability(batch, plans, ANCHOR, "tracking"))
        erased_check(graphs, batch, ticks(ANCHOR, plans[5]))
    alt_labels = examples({ANCHOR: first.view}, source_terminal)[ANCHOR]
    alt = simulate(first, second, alt_labels, plans, ANCHOR, alternative=True)
    locks.extend(fingerprints(alt, ANCHOR, "tracking"))
    output = {
        "validation": validations,
        "nested": nested,
        "schedules": pd.DataFrame(visits.values()),
        "coverage": pd.DataFrame(coverage),
        "predictions": pd.DataFrame(locks),
    }
    return output, target_views, runs, alt


def csv(frame):
    return frame.to_csv(index=False, float_format="%.8f", lineterminator="\n")


def write(outputs, folder):
    folder.mkdir(exist_ok=True, parents=True)
    for name, frame in outputs.items():
        (folder / f"{name}.csv").write_text(csv(frame), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=t.DEFAULT)
    parser.add_argument("--out", type=Path, default=Path("runs/night/visit"))
    args = parser.parse_args()
    outputs, _, _, _ = freeze(args.data)
    write(outputs, args.out)
    table = outputs["validation"]
    print(table[table.selected].to_string(index=False))
    print(
        outputs["predictions"].groupby(["hour", "cohort"]).forecasts.first().to_string()
    )


if __name__ == "__main__":
    main()
