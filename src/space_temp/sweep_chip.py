"""Day-seven exported RNA. An independent six-chip, nested model comparison."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .download import verify_file

FILE = "GSE330414_HUVEC_MPS_timecourse_kallisto_rna_seq_TPM_matrix.tsv.gz"
DIGEST = "d91effd3641cc3b7164cb868e2140530b960a77fa1bdddc58c5f4d826864f2ba"
GROUP = np.array(["NHLF"] * 3 + ["ESC"] * 3)
PANEL = 200


def load(path):
    verify_file(path, DIGEST)
    df = pd.read_csv(path, sep="\t", index_col=0, keep_default_na=False)
    columns = []
    for pump, group in enumerate([*GROUP, "NHLF", "NHLF", "NHLF"], 1):
        kind = "HUVEC-Gag-EIF4E" if pump <= 6 else "Control"
        columns += [
            f"Pump{pump:02d}_{kind}_{group}_Day{day:02d}" for day in range(1, 8)
        ]
    if (
        df.shape != (23700, 63)
        or set(df.columns) != set(columns)
        or not df.index.is_unique
        or "Gag-EIF4E" not in df.index
    ):
        raise ValueError("Unexpected matrix dimensions, gene IDs or pump/day labels")
    df = df.drop(index="Gag-EIF4E")
    cube = np.log1p(df[columns[:42]].to_numpy().T.reshape(6, 7, -1))
    if not np.isfinite(cube).all():
        raise ValueError("Invalid TPM")
    return cube[:, :4, :], cube[:, 6, :]


def ridge(x, y, test):
    x = x.reshape(-1, x.shape[-1])
    center = x.mean(0)
    sd = x.std(0)
    sd[sd == 0] = 1
    z = (x - center) / sd
    beta = np.linalg.solve(z.T @ z + np.eye(x.shape[1]), z.T @ (y.ravel() - y.mean()))
    return y.mean() + ((test - center) / sd) @ beta


def predict(early, endpoints, groups, query, group):
    """Fit on a training cube. No query labels or late query features accepted."""
    panel = np.argsort(-early.mean(axis=(0, 1)), kind="stable")[:PANEL]
    x, y = early[:, :, panel], endpoints[:, panel]
    q = query[:, panel]
    peer = groups == group
    if not peer.any():
        raise ValueError("No matching reference")
    pred = {
        "day4": q[-1],
        "ridge_last": ridge(x[:, -1:, :].transpose(0, 2, 1), y, q[-1:].T),
        "ridge_all": ridge(x.transpose(0, 2, 1), y, q.T),
        "peer": y[peer].mean(0),
    }
    for k in range(5):
        w = k / 4
        base = w * pred["peer"] + (1 - w) * y.mean(0)
        delta = q - (w * x[peer].mean(0) + (1 - w) * x.mean(0))
        pred[f"mix{k}_none"] = base
        for label, offset in [
            ("day4", delta[-1]),
            ("recent", delta[-2:].mean(0)),
            ("mean", delta.mean(0)),
            ("early", delta[:-1].mean(0)),
        ]:
            for pct in (0.125, 0.25, 0.5, 0.75, 1):
                pred[f"mix{k}_{label}_{pct}"] = base + pct * offset
    return panel, pred


def select(early, endpoints, groups):
    """Refit the gene panel and calibrators for every inner validation chip."""
    inner = []
    for test in range(len(groups)):
        keep = np.arange(len(groups)) != test
        panel, pred = predict(
            early[keep], endpoints[keep], groups[keep], early[test], groups[test]
        )
        inner.append(
            {
                k: np.abs(v - endpoints[test, panel]).mean()
                for k, v in pred.items()
                if k.startswith("mix")
            }
        )
    loss = pd.DataFrame(inner).mean()
    scopes = {
        "mix_only": ("_none",),
        "mix_plus_last": ("_none", "_day4_"),
        "mix_plus_history": ("_",),
    }
    return {
        scope: min((k for k in loss.index if any(v in k for v in tags)), key=loss.get)
        for scope, tags in scopes.items()
    }


def evaluate(early, day7, groups):
    rows = []
    for i in range(len(groups)):
        keep = np.arange(len(groups)) != i
        inputs = early[keep], day7[keep], groups[keep]
        panel, pred = predict(*inputs, early[i], groups[i])
        best = select(*inputs)
        for name in ("day4", "ridge_last", "ridge_all", "peer", *best):
            model = best.get(name, name)
            rows.append(
                (
                    i + 1,
                    groups[i],
                    name,
                    model,
                    np.abs(day7[i, panel] - pred[model]).mean(),
                )
            )
    return pd.DataFrame(rows, columns=["chip", "condition", "arm", "chosen", "mae"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/search/chip"))
    a = p.parse_args()
    df = evaluate(*load(a.data / FILE), GROUP)
    a.out.mkdir(exist_ok=True, parents=True)
    df.to_csv(a.out / "chips.csv", index=False, float_format="%.8f")
    out = df.groupby("arm").mae.mean().sort_values()
    out.to_csv(a.out / "summary.csv", float_format="%.8f")
    print(out)


if __name__ == "__main__":
    main()
