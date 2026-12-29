"""Reconstruct stage selection from development names and frame numbers only."""

import argparse
import io
import zipfile
from pathlib import Path

import pandas as pd

from . import night_anchor as anchor
from . import night_atlas as atlas
from . import night_epic
from . import night_spacing as spacing

STAGES = sorted([*range(40, 151, 10), 125])


def counts(content, stages=STAGES):
    rows = pd.read_csv(
        io.BytesIO(content), usecols=["time", "cell"], keep_default_na=False
    )
    names = rows.loc[rows.cell.ne("")].groupby("time").cell.agg(set)
    sizes = names.map(len)
    for stage in stages:
        reached = sizes[sizes >= stage]
        if reached.empty:
            continue
        t = int(reached.index[0])
        # Stop following an individual as soon as its name disappears.
        ids = names[t].copy()
        for i in range(t - spacing.HISTORY, t):
            ids.intersection_update(names.get(i, set()))
        record = {"stage": stage, "history": len(ids)}
        for j in range(1, max(spacing.LEADS) + 1):
            ids.intersection_update(names.get(t + j, set()))
            if j in spacing.LEADS:
                record[f"lead{j}"] = len(ids)
        yield record


def screen(path):
    roster = anchor.roster()
    source, _ = atlas.split(roster)
    info = roster.set_index("movie")
    rows = []
    with zipfile.ZipFile(night_epic.fetch(path)) as archive:
        for movie in source:
            content = archive.read(f"CD{movie}.csv")
            rows.extend(
                {"gene": info.loc[movie, "symbol"], **r}
                for r in counts(content, STAGES)
            )
    frame = pd.DataFrame(rows)
    out = []
    for stage, df in frame.groupby("stage"):
        out.append(
            {
                "stage": stage,
                "movies": len(df),
                "history": df.history.sum(),
                "lead4": df.lead4.sum(),
                "genes4": df[df.lead4.gt(0)].gene.nunique(),
                "lead8": df.lead8.sum(),
                "genes8": df[df.lead8.gt(0)].gene.nunique(),
            }
        )
    result = pd.DataFrame(out)
    if (
        list(result.stage) != STAGES
        or result.loc[result.lead4.idxmax(), "stage"] != anchor.STAGE
    ):
        raise ValueError("Cannot reproduce the development stage choice")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=night_epic.DEFAULT)
    p.add_argument("--out", type=Path, default=Path("runs/night/anchor"))
    args = p.parse_args()
    table = screen(args.data)
    args.out.mkdir(exist_ok=True, parents=True)
    table.to_csv(args.out / "stages.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
