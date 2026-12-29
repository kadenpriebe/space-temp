"""Score the frozen live-signaling forecasts on reserved single-cell RNA."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_transcript as model


def decisions(mean, per_group):
    w = per_group.pivot(index="prefix", columns="method", values="rho")
    if len(w) != 4 or w.isna().any().any():
        raise ValueError("All four primary groups are required")
    current_wins = int((w.ordered > w.current).sum())
    reassign_wins = int((w.ordered > w.reassigned).sum())
    gain = mean.ordered - mean.current
    sorted_gain = mean.ordered - mean["sorted"]
    summary_gain = mean.ordered - mean["summary"]
    passed = mean.ordered >= 0.10 and gain >= 0.030 and current_wins >= 3
    timing = passed and min(sorted_gain, summary_gain) >= 0.020 and reassign_wins == 4
    return pd.DataFrame(
        [
            {
                "ordered": mean.ordered,
                "gain_current": gain,
                "wins_current": current_wins,
                "gain_sorted": sorted_gain,
                "gain_summary": summary_gain,
                "wins_reassigned": reassign_wins,
                "primary": passed,
                "timing": timing,
            }
        ]
    )


def check(locks, frames):
    for name, frame in frames.items():
        frozen = (locks / f"{name}.csv").read_bytes()
        if frozen != frame.to_csv(index=False, float_format="%.9f").encode():
            raise ValueError(f"Cannot reproduce {name}. Do not score.")


def score(data, locks):
    groups, path, stats, pred, rebuilt = model.freeze(data)
    check(locks, rebuilt)
    panels = {
        "selected": stats.selected.values,
        "frequent": stats.frequent.values,
        "all": np.ones(len(stats), dtype=bool),
    }
    rows = []
    for split in ["primary", "later"]:
        group = groups[split]
        measurements = model.expression(path, group.index)
        for prefix, part in group.groupby(group):
            actual = measurements.loc[part.index, stats.index].values
            constant = np.ptp(actual, axis=0) == 0
            for (s, g, method), arr in pred.items():
                if (s, g) != (split, prefix):
                    continue
                scores = model.spearman(actual, arr)
                for name, take in panels.items():
                    rows.append(
                        [
                            split,
                            prefix,
                            len(part),
                            name,
                            take.sum(),
                            constant[take].sum(),
                            method,
                            scores[take].mean(),
                        ]
                    )
    detail = pd.DataFrame(
        rows,
        columns=[
            "split",
            "prefix",
            "cells",
            "panel",
            "genes",
            "constant",
            "method",
            "rho",
        ],
    )
    avg = detail.groupby(["split", "panel", "method"]).rho.mean().unstack()
    primary = detail[detail.split.eq("primary") & detail.panel.eq("selected")]
    gates = decisions(avg.loc["primary", "selected"], primary)
    return {"groups": detail, "scores": avg.reset_index(), "decision": gates}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/gse94383"))
    p.add_argument("--out", type=Path, default=Path("runs/night/transcript-score"))
    p.add_argument("--locks", type=Path, default=Path("results/night/transcript"))
    args = p.parse_args()
    frames = score(args.data, args.locks)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.to_csv(args.out / f"{name}.csv", index=False, float_format="%.9f")
    print(frames["scores"].to_string(index=False))
    print(frames["decision"].to_string(index=False))


if __name__ == "__main__":
    main()
