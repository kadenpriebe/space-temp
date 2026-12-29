"""When two tracks converge in brightness, which one is brighter next?"""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_atlas as atlas
from . import night_epic
from . import night_reliability as cohort
from . import night_spacing as spacing
from .temporal import get_tracks
from .temporal import perturbations as pm

MATCHES = ("primary", "tight", "wide", "opposite", "disjoint")
METHODS = ("current", "mean", "trend", "recent")


def pairs(x, tag):
    """Build a fixed graph using first and current measurements only."""
    if tag not in MATCHES or x.ndim != 2 or x.shape[1] < 5 or not np.isfinite(x).all():
        raise ValueError("Invalid matching inputs")
    i, j = np.triu_indices(len(x), k=1)
    now = x[:, -1]
    first = x[:, 0]
    gap = np.abs(now[i] - now[j])
    limit = {"tight": 0.05, "wide": 0.20}.get(tag, 0.10)
    take = (gap <= limit) & (np.abs(first[i] - first[j]) >= 0.20)
    if tag == "opposite":
        take &= (now[i] - first[i]) * (now[j] - first[j]) < 0
    if tag == "disjoint":
        used = set()
        for k in np.argsort(gap, kind="stable"):
            if not take[k]:
                continue
            if i[k] in used or j[k] in used:
                take[k] = False
            else:
                used.update([i[k], j[k]])
    return i[take], j[take]


def observe(x, lead):
    start, now = x[:, 0], x[:, -1]
    values = np.column_stack(
        (
            now,
            (start + now) / 2,
            now + (now - start) * lead / (x.shape[1] - 1),
            x[:, -5:].mean(1),
        )
    )
    output = {}
    for tag in MATCHES:
        i, j = pairs(x, tag)
        output[tag] = i, j, np.sign(values[i] - values[j])
    return output


def count(plans, target):
    rows = []
    for name, (i, j, forecast) in plans.items():
        delta = target[i] - target[j]
        lost = ~np.isfinite(delta)
        keep = ~lost & (delta != 0)
        scores = (1 + forecast[keep] * np.sign(delta[keep, None])) / 2
        gap = (scores[:, 1] - scores[:, 0]).sum()
        # A missing pair can change the gap by 0, 1/2 or 1 depending on its forecasts.
        radius = np.abs(forecast[lost, 1] - forecast[lost, 0]).sum() / 2
        denominator = keep.sum() + lost.sum()
        rows.append(
            {
                "match": name,
                "pairs": len(i),
                "cells": len(np.unique(np.r_[i, j])),
                "lost": lost.sum(),
                "ties": (delta == 0).sum(),
                "scored": keep.sum(),
                "cells_scored": len(np.unique(np.r_[i[keep], j[keep]])),
                "lower": (gap - radius) / denominator if denominator else np.nan,
                "upper": (gap + radius) / denominator if denominator else np.nan,
                **{
                    key: scores[:, a].mean() if keep.any() else np.nan
                    for a, key in enumerate(METHODS)
                },
            }
        )
    return rows


def organoid(folder, name):
    content = (folder / name).read_bytes()
    native = name in get_tracks.FILES
    (get_tracks.verify if native else pm.verify)(name, content)
    doc = json.loads(content)
    obs = cohort.observed(doc)
    if obs is None:
        return []
    table, last, norm = obs
    field = pm._signals(doc, range(pm.CUTOFF + 1))
    edges = pm._edges(doc, pm.CUTOFF)
    tracks = []
    for key in sorted(field[0]):
        path, _ = pm._follow(edges, (0, key), pm.CUTOFF)
        if path is not None and all(pt in field[t] for t, pt in enumerate(path)):
            tracks.append(path)
    if [p[-1] for p in tracks] != last:
        raise ValueError("Track mismatch")
    raw = np.array([[field[t][pt] for t, pt in enumerate(p)] for p in tracks])
    x = raw[:, :, 0] / raw[:, :, 1] / norm
    if not np.allclose((x[:, 0] + x[:, -1]) / 2, table.two):
        raise ValueError("Anchor mismatch")
    plans = observe(x, 20)
    # Resolve labels by the established roster only after all pairs are fixed.
    old = cohort.movie(folder, name)
    if not np.array_equal(old.persistence, x[:, -1]):
        raise ValueError("Labels are not in the forecast order")
    stem = Path(name).stem
    code = pm.acquisition(stem)
    study = "original" if native else ("WKS220" if code == "WKS220" else "ablation")
    return [
        {
            "study": study,
            "lead": 20,
            "group": stem if native else code,
            "movie": stem,
            **row,
        }
        for row in count(plans, old.future.values)
    ]


def embryos(archive):
    table, movies = atlas.load(archive)
    _, held = atlas.split(table)
    prepared = {}
    with zipfile.ZipFile(archive) as z:
        for name in held:
            m = movies[name]
            data = z.read(f"CD{name}.csv")
            m, _ = spacing.extend(m, atlas.window(data, m.cut - 16, m.cut))
            prepared[name] = (
                m,
                {lead: observe(m.signal, lead) for lead in spacing.LEADS},
            )
        rows = []
        for name, (m, plans) in prepared.items():
            y = spacing.outcomes(m, z.read(f"CD{name}.csv"))
            for lead, comparison in plans.items():
                rows.extend(
                    {
                        "study": "epic",
                        "lead": lead,
                        "group": m.gene,
                        "movie": name,
                        **row,
                    }
                    for row in count(comparison, y[lead].y)
                )
    return rows


def summarize(rows):
    results = []

    def aggregate(f, columns):
        return f.groupby("group")[columns].mean().mean()

    for (name, lead, match), df in rows.groupby(["study", "lead", "match"]):
        use = df[df.scored > 0]
        totals = df[["pairs", "cells", "lost", "ties", "scored", "cells_scored"]].sum()
        base = {
            "study": name,
            "lead": lead,
            "match": match,
            "movies": len(df),
            "movies_scored": len(use),
            "groups_scored": use.group.nunique(),
            **totals.to_dict(),
        }
        bounds = aggregate(df, ["lower", "upper"]).to_dict()
        avg = aggregate(use, list(METHODS)).to_dict()
        changes = []
        if len(use) > 1:
            for m in use.movie:
                tmp = aggregate(use[use.movie.ne(m)], ["current", "mean"])
                changes.append(tmp["mean"] - tmp["current"])
        ok = len(use) >= 3 and totals["scored"] >= 20
        gain = avg["mean"] - avg["current"]
        decision = "inconclusive"
        if ok:
            decision = "pass" if gain >= 0.05 and avg["mean"] > 0.55 else "miss"
        results.append(
            {
                **base,
                **avg,
                "gain": gain,
                **bounds,
                "omit_min": min(changes, default=np.nan),
                "omit_max": max(changes, default=np.nan),
                "decision": decision,
                **{
                    "pooled_" + k: np.average(use[k], weights=use.scored)
                    if len(use)
                    else np.nan
                    for k in METHODS
                },
            }
        )
    return pd.DataFrame(results)


def run(training, data, archive):
    collection = []
    for folder, names in [(training, get_tracks.FILES), (data, pm.RECORDINGS)]:
        for name in sorted(names):
            collection.extend(organoid(folder, name))
    collection.extend(embryos(archive))
    rows = pd.DataFrame(collection)
    summary = summarize(rows)
    primary = summary[summary.match.eq("primary")].set_index("study")
    if (
        primary.loc["ablation", "pairs"] != 87
        or primary.loc["original", "pairs"] != 149
    ):
        raise ValueError("Primary cohort changed")
    return {"summary": summary, "movies": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", type=Path, default=Path("data/tracks"))
    p.add_argument("--data", type=Path, default=Path("data/perturbations"))
    p.add_argument("--archive", type=Path, default=night_epic.DEFAULT)
    p.add_argument("--out", type=Path, default=Path("runs/night/matched"))
    args = p.parse_args()
    frames = run(args.training, args.data, args.archive)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, df in frames.items():
        df.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    print(frames["summary"].query("match=='primary'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
