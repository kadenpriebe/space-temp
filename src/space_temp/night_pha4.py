"""Lock Gan-only forecasts for the older EPIC pha-4 series before scoring."""

import argparse
import csv
import hashlib
import io
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from . import night_epic as archive
from . import night_worm as worm
from . import night_worm_history as history
from . import night_worm_score as scoring

# The date on the experiment page occasionally differs from the filename.
# The 15 series are the intersection of EPIC's pha-4 page with the CD release.
SERIES = {
    "20060629_pha4_b2": ("20060629", "RW10062"),
    "20060706_pha4_b2": ("20060706", "RW10062"),
    "20060817_pha4_b2": ("20060817", "RW10062"),
    "20060818_pha4_b2": ("20060819", "RW10062"),
    "20061215_pha4I2L_11": ("20061216", "RW10110"),
    "20070305_pha4I2L_6": ("20070306", "RW10109"),
    "20070306_pha4_I2L_3": ("20070307", "RW10118"),
    "20070314_pha4A1L_20_10026": ("20070314", "RW10124"),
    "20070319_pha4_I1LBBB": ("20070319", "RW10119"),
    "20080418_pha-4_3E3C5_1": ("20080418", "RW10425"),
    "20080507_pha-4_3E3C5_1": ("20080507", "RW10425"),
    "20080507_pha-4_3E3C5_1xx": ("20080507", "RW10425"),
    "20080508_pha-4_3E3C5_1_L2": ("20080508", "RW10425"),
    "20080508_pha-4_3E3C5_1yy_L1": ("20080508", "RW10425"),
    "20080508_pha-4_3E3C5_1yy_L2": ("20080508", "RW10425"),
}
STAGE = 200
ZSCALE = 5.7471  # Gan pixel convention, a geometry assumption on EPIC
PENALTY = 0.01
SOURCE_LOCK = Path("results/night/worm/predictions.csv")
METHODS = [*worm.METHODS, *history.ARMS, "swapped"]
KEYS = ["movie", "date", "cell", "cutoff", "center", "iqr"]
COLUMNS = [*KEYS, *METHODS]


def member(movie):
    if movie not in SERIES:
        raise ValueError("Expected a curated EPIC pha-4 series")
    return f"CD{movie}.csv"


def stage(annotations, movie):
    """Read identifiers only. The CD rows need not be ordered by frame."""
    names = defaultdict(set)
    with annotations.open(member(movie)) as stream:
        header = next(stream).decode().strip().split(",")
        if header[:3] != ["cellTime", "cell", "time"]:
            raise ValueError("Unexpected EPIC identifiers")
        for line in stream:
            _, cell, raw_time, _ = line.split(b",", 3)
            cells = names[int(raw_time)]
            if not cell.strip() or cell in cells:
                raise ValueError("Missing or duplicate cell identifier")
            cells.add(cell)
    return min((t for t, cells in names.items() if len(cells) >= STAGE), default=None)


def window(annotations, movie, first, last):
    """Convert only measurements in the requested interval."""
    rows = []
    with annotations.open(member(movie)) as stream:
        records = csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8"))
        for rec in records:
            t = int(rec["time"])
            if first <= t <= last:
                rows.append(
                    (rec["cell"], t, *(rec[c] for c in ("blot", "x", "y", "z")))
                )
    df = pd.DataFrame(rows, columns=["cell", "frame", "blot", "x", "y", "z"])
    if df.duplicated(["cell", "frame"]).any() or df.cell.eq("").any():
        raise ValueError("Invalid cell names")
    for name in ("blot", "x", "y", "z"):
        df[name] = pd.to_numeric(df[name], errors="coerce")
    return df


def features(prefix, movie, cut):
    """Apply the JIM767 feature definitions without fabricating an EPIC clock."""
    out, audit = worm.predict(prefix, movie, (cut, None, None, None), ZSCALE)
    out = out.drop(columns=["lead_s", "history_s"])
    out["date"] = SERIES[movie][0]
    if not audit["iqr_positive"] or audit["valid_current"] < 13:
        raise ValueError(f"Unscalable EPIC field in {movie}. Transfer is inconclusive.")
    values = prefix.pivot(index="cell", columns="frame", values="blot")
    out[history.PAST] = values.loc[out.cell, range(cut - worm.STEPS, cut)].to_numpy()
    out = out[np.isfinite(out[history.PAST]).all(axis=1)].copy()
    if out.empty:
        raise ValueError("No complete EPIC histories")

    now = prefix[prefix.frame == cut].set_index("cell").sort_index()
    valid = now[np.isfinite(now[["blot", "x", "y", "z"]]).all(axis=1)]
    median = now.loc[np.isfinite(now.blot), "blot"].median()
    out["center"] = median
    xyz = valid[["x", "y", "z"]].to_numpy() * [1, 1, ZSCALE]
    ids = valid.index.get_indexer(out.cell)
    out["rank"] = valid.blot.rank(pct=True).to_numpy()[ids]
    z = (xyz - xyz.mean(axis=0)) / np.maximum(xyz.std(axis=0), 1e-8)
    out[["sx", "sy", "sz"]] = z[ids]
    out["radius"] = np.linalg.norm(z[ids], axis=1)
    distance = cdist(xyz[ids], xyz)
    distance[np.arange(len(ids)), ids] = np.inf
    nearest = np.argsort(distance, axis=1, kind="stable")[:, :12]
    field = (valid.blot.to_numpy() - median) / out.iqr.iloc[0]
    d = np.take_along_axis(distance, nearest, axis=1)
    for n in (4, 12):
        signals = field[nearest[:, :n]]
        out[f"gap{n}"] = d[:, :n].mean(axis=1)
        out[f"near{n}"] = signals.mean(axis=1)
        out[f"spread{n}"] = signals.std(axis=1)
    return out.reset_index(drop=True), audit


def observed(path):
    audit, films = [], []
    seen = set()
    with zipfile.ZipFile(path) as annotations:
        for movie, (date, strain) in SERIES.items():
            cut = stage(annotations, movie)
            info = {
                "movie": movie,
                "date": date,
                "strain": strain,
                "fusion": "protein" if strain == "RW10425" else "promoter",
                "cutoff": cut,
                "nuclei": None,
                "valid_current": None,
                "forecast_n": 0,
                "status": "below_stage",
            }
            if cut is not None:
                prefix = window(annotations, movie, cut - worm.STEPS, cut)
                obs, stats = features(prefix, movie, cut)
                key = prefix.sort_values(["frame", "cell"]).drop(columns="frame")
                signature = hashlib.sha256(key.to_csv(index=False).encode()).digest()
                if signature in seen:
                    raise ValueError("Duplicate reporter and coordinate histories")
                seen.add(signature)
                films.append(obs)
                info.update(
                    nuclei=stats["nuclei"],
                    valid_current=stats["valid_current"],
                    forecast_n=len(obs),
                    status="frozen",
                )
            audit.append(info)
    return pd.concat(films, ignore_index=True), pd.DataFrame(audit).convert_dtypes()


def training(folder, source_lock):
    """Use all nine earlier Gan study series. No EPIC labels enter here."""
    worm.fetch(folder)
    source = scoring.open_after_check(history.visible(folder), folder, source_lock)
    train = source[source.status == "ok"]
    if (len(train), train.movie.nunique(), train.date.nunique()) != (1280, 9, 5):
        raise ValueError("Original JIM767 cohort required")
    return train


def predict(train, obs):
    """Freeze one setting. Swap all earlier readings before outcomes are known."""
    n = len(obs)
    views = history.challenges(obs).iloc[: 2 * n]
    fitted = history.grid(train, views, penalties=[PENALTY])
    out = obs[KEYS].copy()
    for method in worm.METHODS:
        out[method] = fitted[method, "fixed", "signal", 0.0][:n]
    for method in history.ARMS:
        out[method] = fitted[method, "mixed", "signal", PENALTY][:n]
    out["swapped"] = fitted["unordered", "mixed", "signal", PENALTY][n:]
    return out[COLUMNS]


def freeze(folder, source_lock, path):
    train = training(folder, source_lock)
    obs, audit = observed(archive.fetch(path))
    # Bound peak memory. Pairs never cross recordings.
    batches = np.arange(obs.movie.nunique()) // 3
    groups = obs.movie.map(dict(zip(obs.movie.unique(), batches)))
    frames = [predict(train, group) for _, group in obs.groupby(groups)]
    return pd.concat(frames, ignore_index=True), audit


def fingerprint(frame):
    if frame.duplicated(["movie", "cell"]).any():
        raise ValueError("Duplicate predictions")
    if not np.isfinite(frame[["center", "iqr", *METHODS]]).all().all():
        raise ValueError("Nonfinite predictions")
    records = []
    for name, group in frame.groupby("movie", sort=True):
        payload = group.sort_values("cell")[COLUMNS].to_csv(
            index=False, float_format="%.6f", lineterminator="\n"
        )
        records.append((name, len(group), hashlib.sha256(payload.encode()).hexdigest()))
    return pd.DataFrame(records, columns=["movie", "forecast_n", "sha256"])


def arguments(parser):
    parser.add_argument("--training", type=Path, default=Path("data/worm"))
    parser.add_argument("--source-lock", type=Path, default=SOURCE_LOCK)
    parser.add_argument("--archive", type=Path, default=archive.DEFAULT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--out", type=Path, default=Path("runs/night/pha4"))
    args = parser.parse_args()
    frame, audit = freeze(args.training, args.source_lock, args.archive)
    args.out.mkdir(parents=True, exist_ok=True)
    audit.to_csv(args.out / "prefix.csv", index=False)
    fingerprint(frame).to_csv(args.out / "predictions.csv", index=False)
    print(f"Froze {len(frame)} forecasts across {frame.movie.nunique()} EPIC series.")


if __name__ == "__main__":
    main()
