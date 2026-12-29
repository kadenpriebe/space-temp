"""Separate smoothing from order in the previously studied Gan to EPIC transfer."""

import argparse
import hashlib
import itertools
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_pha4 as transfer
from . import night_pha4_score as published
from . import night_worm as worm
from . import night_worm_history as history
from . import night_worm_score as score

LEADS = (1, 4, 8)
CONTEXTS = {"brightness": "c", "identity": "ci", "field": "cis"}
VIEWS = {"snapshot": "", "pooled": "m", "sorted": "mb", "ordered": "mt"}
GRID = history.PENALTIES
FIXED = GRID.index(transfer.PENALTY)
BUDGETS = ("fixed", "source_cv")
CONTRASTS = {"smoothing": ("snapshot", "pooled"), "timing": ("sorted", "ordered")}
LOSSES = ["carry", "equal_mean", "convex", *VIEWS, "swapped", "permuted"]
BOUNDS = [f"{k}_{side}" for k in CONTRASTS for side in ("lower", "upper")]
GROUP = ["lead", "cohort", "budget", "context"]


def outcomes(obs, reader):
    """Identify continuous tracks separately at each lead, without substituting daughters."""
    if obs.duplicated(["movie", "cell"]).any() or set(history.LABELS) & set(obs):
        raise ValueError("Expected unique forecast keys without follow-up")
    targets = pd.DataFrame(np.nan, index=obs.index, columns=LEADS)
    for movie, group in obs.groupby("movie"):
        (cut,) = group.cutoff.unique()
        frames = reader(movie, cut + 1, cut + max(LEADS))
        if frames.duplicated(["cell", "frame"]).any():
            raise ValueError("Duplicate observations in follow-up")
        for lead in LEADS:
            sub = frames[frames.frame.between(cut + 1, cut + lead)]
            continuous = group.cell.map(sub.groupby("cell").size()).eq(lead)
            endpoint = sub[sub.frame == cut + lead].set_index("cell").blot
            raw = group.cell.map(endpoint)
            targets.loc[group.index, lead] = raw.where(continuous & np.isfinite(raw))
    return targets


def prior(obs):
    return np.column_stack([history.normalized(obs, key) for key in history.PAST])


def mean_features(raw, current):
    avg = raw.mean(axis=1)
    return np.column_stack(
        [avg, np.arcsinh(avg), current - avg, np.arcsinh(current) - np.arcsinh(avg)]
    )


def deviations(raw):
    delta = raw - raw.mean(axis=1, keepdims=True)
    return np.column_stack([delta, np.arcsinh(delta)])


def context(train, query):
    """Feature scaling, weights and every fit use the training dates only."""
    if set(train.date) & set(query.date) or set(history.LABELS) & set(query):
        raise ValueError("A query cannot overlap training dates or contain labels")
    w = history.weights(train)
    table = pd.concat([train[query.columns], query], ignore_index=True)
    raw = prior(table)
    now = history.normalized(table, "persistence")
    base = history.blocks(table)
    data = {
        "c": base["c"],
        "s": base["s"],
        "m": mean_features(raw, now),
        "b": deviations(np.sort(raw, axis=1)),
        "t": deviations(raw),
    }
    grams = {k: history.kernel(v, w, True) for k, v in data.items()}
    grams["i"] = history.lineage(table.cell, len(train))
    change = history.normalized(train, "future") - now[: len(w)]
    return w, change, now, raw, grams


def fit(g, w, change):
    """Return dual coefficients and intercepts for all eight weighted ridge fits."""
    root = np.sqrt(w)
    mean = g @ w
    centered = g - mean[:, None] - mean[None, :] + w @ mean
    values, vectors = np.linalg.eigh(root[:, None] * centered * root[None, :])
    basis = root[:, None] * vectors
    mu = w @ change
    projection = basis.T @ (change - mu)
    denom = np.maximum(values[:, None], 0) + np.array(GRID)
    beta = basis @ (projection[:, None] / denom)
    # Center query similarities algebraically, so a new temporal block alone
    # can be substituted in a trained forecast without solving again.
    beta -= w[:, None] * beta.sum(axis=0)
    return beta, mu - mean @ beta


def models(grams, w, change):
    n = len(w)
    for name, base in CONTEXTS.items():
        for view, extra in VIEWS.items():
            keys = base + extra
            g = sum(grams[k] for k in keys) / len(keys)
            beta, intercept = fit(g[:n], w, change)
            yield (name, view), g[n:] @ beta + intercept, beta / len(keys)


def select(train):
    """Select only a penalty, independently per arm, with equal validation budgets."""
    losses = {}
    for date in sorted(train.date.unique()):
        test = train[train.date == date]
        obs = test.drop(columns=history.LABELS)
        w, y, now, _, grams = context(train[train.date != date], obs)
        truth = history.normalized(test, "future")[:, None]
        for arm, delta, _ in models(grams, w, y):
            pred = now[len(w) :, None] + np.clip(delta, y.min(), y.max())
            errors = history.weights(test) @ np.abs(pred - truth)
            losses[arm] = losses.get(arm, 0.0) + errors / train.date.nunique()
    return losses


def convex_weight(current, past_mean, future, w):
    """Exact weighted MAE minimizer for current + alpha * (past_mean - current)."""
    x = past_mean - current
    use = x != 0
    if not use.any():
        return 0.0
    targets = (future[use] - current[use]) / x[use]
    weights = w[use] * np.abs(x[use])
    order = np.argsort(targets)
    k = np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)
    return float(np.clip(targets[order[k]], 0.0, 1.0))


def forecast(train, query):
    """Issue every prediction, including the perturbations, before resolving the test set."""
    losses = select(train)
    w, y, now, raw, grams = context(train, query)
    n = len(w)
    current = now[n:]
    avg = raw.mean(axis=1)
    alpha = convex_weight(now[:n], avg[:n], now[:n] + y, w)
    simple = {
        "carry": current,
        "equal_mean": current + 0.8 * (avg[n:] - current),
        "convex": current + alpha * (avg[n:] - current),
    }

    def signal(delta):
        return current + np.clip(delta, y.min(), y.max())

    choices = []
    results = {(c, b): dict(simple) for c in CONTEXTS for b in BUDGETS}
    movable = {}
    for (c, view), delta, beta in models(grams, w, y):
        loss = losses[c, view]
        best = int(np.argmin(loss))
        choices.append(
            {
                "context": c,
                "view": view,
                "fixed": GRID[FIXED],
                "selected": GRID[best],
                "alpha": alpha,
                **{
                    f"loss_{value:g}": val
                    for value, val in zip(GRID, loss, strict=True)
                },
            }
        )
        for budget, k in zip(BUDGETS, (FIXED, best), strict=True):
            results[c, budget][view] = signal(delta[:, k])
            if view in ("ordered", "pooled"):
                movable[c, budget, view] = delta[:, k], beta[:, k]

    # Swap whole pasts between neighboring brightness ranks in each broad
    # lineage, before filtering on later track retention.
    swap = exchanged(query)
    changed = np.vstack([raw[:n], prior(swap)])
    diff = history.kernel(mean_features(changed, now), w, True)[n:] - grams["m"][n:]
    for (c, budget), predictions in results.items():
        delta, coef = movable[c, budget, "pooled"]
        predictions["swapped"] = signal(delta + diff @ coef)
        predictions["permuted"] = []

    # The pooled and sorted blocks cannot change under reordering. Substitute
    # only the ordered deviation kernel and retain every permutation's output.
    permutations = itertools.permutations(range(raw.shape[1]))
    next(permutations)  # omit identity
    for order in permutations:
        altered = np.vstack([raw[:n], raw[n:, order]])
        diff = history.kernel(deviations(altered), w, True)[n:] - grams["t"][n:]
        for (c, budget), predictions in results.items():
            delta, coef = movable[c, budget, "ordered"]
            predictions["permuted"].append(signal(delta + diff @ coef))
    for predictions in results.values():
        predictions["permuted"] = np.asarray(predictions["permuted"])
        if not all(np.isfinite(z).all() for z in predictions.values()):
            raise ValueError("Nonfinite forecast")
    return results, pd.DataFrame(choices)


def simplex(signals, y, w):
    """Search the same 10,626 nonnegative five-reading averages for both encodings."""
    # Split 20 identical tokens into five bins, using four separators.
    bars = np.array(list(itertools.combinations(range(24), 4)))
    weights = (np.diff(bars, axis=1, prepend=-1, append=24) - 1) / 20
    losses = []
    for batch in np.array_split(weights, 42):
        losses.append(w @ np.abs(signals @ batch.T - y[:, None]))
    return weights[np.argmin(np.concatenate(losses))]


def exchanged(obs):
    n = len(obs)
    return history.challenges(obs).iloc[n : 2 * n].reset_index(drop=True)


def checks(train, query, swapped_train, fixed):
    """Secondary controls after reviewing the main results, with no target fitting."""
    n = len(train)
    w = history.weights(train)
    table = pd.concat([train[query.columns], query], ignore_index=True)
    current = history.normalized(table, "persistence")
    y = history.normalized(train, "future")
    change = y - current[:n]
    base = history.kernel(history.blocks(table)["c"], w, True)
    raw = prior(table)
    older = raw[n:].mean(axis=1)
    current_test = current[n:]
    clipped = np.clip(
        fixed["pooled"],
        np.minimum(current_test, older),
        np.maximum(current_test, older),
    )
    result = {k: fixed[k] for k in ("snapshot", "pooled", "convex", "swapped")}
    result["restricted"] = clipped

    def refit(alt):
        g = 0.5 * (base + history.kernel(mean_features(alt, current), w, True))
        beta, bias = fit(g[:n], w, change)
        correction = g[n:] @ beta[:, FIXED] + bias[FIXED]
        return current_test + np.clip(correction, change.min(), change.max())

    result["copy_current"] = refit(np.repeat(current[:, None], 4, axis=1))
    result["refit_swapped"] = refit(
        np.vstack([prior(swapped_train), prior(exchanged(query))])
    )

    coefficients = []
    for method, values in (("by_size", np.sort(raw, axis=1)), ("by_time", raw)):
        signals = np.column_stack([values, current])
        weights = simplex(signals[:n], y, w)
        result[method] = signals[n:] @ weights
        coefficients.append(
            {
                "method": method,
                "current": weights[-1],
                **{f"earlier_{i + 1}": v for i, v in enumerate(weights[:-1])},
            }
        )
    return result, coefficients


def check_scores(query, targets, checks_by_lead):
    rows = []
    for lead, forecasts in checks_by_lead.items():
        truth = ((targets[lead] - query.center) / query.iqr).to_numpy()
        eligible = np.isfinite(truth)
        losses = pd.DataFrame({k: np.abs(y - truth) for k, y in forecasts.items()})
        losses["fraction_restricted"] = (
            forecasts["restricted"] != forecasts["pooled"]
        ).astype(float)
        named = losses.assign(date=query.date, movie=query.movie)[eligible]
        per_date = named.groupby(["date", "movie"]).mean().groupby(level=0).mean()
        if len(per_date) != query.date.nunique():
            raise ValueError("A date has no retained rows")
        per_date.loc["all"] = per_date.mean()
        rows.append(per_date.reset_index().assign(lead=lead))
    return pd.concat(rows, ignore_index=True)


def errors(pred, truth, idx):
    """Use a common mask. Average errors, never predictions, over 23 permutations."""
    keep = np.isfinite(truth[idx])
    if not keep.any():
        raise ValueError("One recording has no evaluable targets")
    got, lost = idx[keep], idx[~keep]
    row = {"forecast_n": len(idx), "retained": len(got)}
    for name in LOSSES:
        row[name] = np.abs(pred[name][..., got] - truth[got]).mean()
    for key, (a, b) in CONTRASTS.items():
        measured = (row[a] - row[b]) * len(got)
        gap = np.abs(pred[a][lost] - pred[b][lost]).sum()
        row[key + "_lower"] = (measured - gap) / len(idx)
        row[key + "_upper"] = (measured + gap) / len(idx)
    return row


def average(rows):
    return {
        "forecast_n": rows.forecast_n.sum(),
        "retained": rows.retained.sum(),
        **rows[[*LOSSES, *BOUNDS]].mean(skipna=False).to_dict(),
    }


def compare(dates):
    row = average(dates)
    row["dates"] = len(dates)
    for key, (a, b) in CONTRASTS.items():
        row[key + "_pct"] = 100 * (1 - row[b] / row[a]) if row[a] > 0 else np.nan
        row[key + "_wins"] = int((dates[a] > dates[b]).sum())
        gains = []
        for d in dates.date:
            others = dates[dates.date != d]
            denom = others[a].mean()
            if denom > 0:
                gains.append(100 * (1 - others[b].mean() / denom))
        row[key + "_omit_min"] = min(gains, default=np.nan)
        row[key + "_omit_max"] = max(gains, default=np.nan)
    row["swap_wins"] = int((dates.swapped > dates.pooled).sum())
    row["shuffle_wins"] = int((dates.permuted > dates.ordered).sum())
    return row


def evaluate(query, audit, forecasts, targets):
    if not query.index.equals(targets.index) or not query.index.equals(
        pd.RangeIndex(len(query))
    ):
        raise ValueError("Outcomes and forecasts must share one ordered roster")
    fusions = audit.set_index("movie").fusion.to_dict()
    common = np.isfinite(targets).all(axis=1).to_numpy()
    records = []
    for lead in LEADS:
        normalized = ((targets[lead] - query.center) / query.iqr).to_numpy()
        for cohort in ("native", "common"):
            truth = (
                normalized
                if cohort == "native"
                else np.where(common, normalized, np.nan)
            )
            for (context, budget), pred in forecasts[lead].items():
                for movie, group in query.groupby("movie"):
                    records.append(
                        {
                            "lead": lead,
                            "cohort": cohort,
                            "budget": budget,
                            "context": context,
                            "movie": movie,
                            "date": group.date.iloc[0],
                            "fusion": fusions[movie],
                            **errors(pred, truth, group.index.to_numpy()),
                        }
                    )
    movies = pd.DataFrame(records)
    units = [*GROUP, "date", "fusion"]
    dates = pd.DataFrame(
        [
            {**dict(zip(units, key, strict=True)), **average(group)}
            for key, group in movies.groupby(units, sort=True)
        ]
    )
    summaries = []
    for key, group in dates.groupby(GROUP, sort=True):
        for scope in ("all", "promoter", "protein"):
            rows = group if scope == "all" else group[group.fusion == scope]
            summaries.append(
                {**dict(zip(GROUP, key, strict=True)), "scope": scope, **compare(rows)}
            )
    return {"movies": movies, "dates": dates, "summary": pd.DataFrame(summaries)}


def run(folder, source_lock, path):
    worm.fetch(folder)
    source = history.visible(folder)
    checked = score.open_after_check(source, folder, source_lock)
    source_y = outcomes(
        source, lambda movie, a, b: worm.rows(folder / f"CD{movie}.csv", a, b)
    )
    if not np.allclose(source_y[4], checked.future, equal_nan=True):
        raise ValueError("Source cohort changed at four frames")
    path = transfer.archive.fetch(path)
    query, audit = transfer.observed(path)
    payload = audit.to_csv(index=False, lineterminator="\n").encode()
    if hashlib.sha256(payload).hexdigest() != published.PREFIX:
        raise ValueError("EPIC pha-4 roster changed")

    forecasts, selections = {}, []
    shuffled = exchanged(source)
    extra, filters = {}, []
    for lead in LEADS:
        train = source.assign(future=source_y[lead], status="ok").dropna(
            subset=["future"]
        )
        forecasts[lead], report = forecast(train, query)
        selections.append(report.assign(lead=lead, training_n=len(train)))
        extra[lead], coef = checks(
            train,
            query,
            shuffled.loc[train.index],
            forecasts[lead]["brightness", "fixed"],
        )
        filters.extend({**row, "lead": lead} for row in coef)
    with zipfile.ZipFile(path) as annotations:
        target_y = outcomes(
            query, lambda movie, a, b: transfer.window(annotations, movie, a, b)
        )
    if target_y[4].notna().sum() != 1918:
        raise ValueError("Original EPIC outcome roster changed")
    result = evaluate(query, audit, forecasts, target_y)
    result["selection"] = pd.concat(selections, ignore_index=True)
    result["filters"] = pd.DataFrame(filters)
    result["checks"] = check_scores(query, target_y, extra)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    transfer.arguments(parser)
    parser.add_argument("--out", type=Path, default=Path("runs/night/smooth"))
    args = parser.parse_args()
    outputs = run(args.training, args.source_lock, args.archive)
    args.out.mkdir(parents=True, exist_ok=True)
    for key, frame in outputs.items():
        frame.to_csv(args.out / f"{key}.csv", index=False, float_format="%.8f")
    summary = outputs["summary"]
    primary = summary[
        (summary.scope == "all")
        & (summary.cohort == "native")
        & (summary.context == "brightness")
    ]
    print(
        primary[["lead", "budget", "retained", *LOSSES]].round(6).to_string(index=False)
    )


if __name__ == "__main__":
    main()
