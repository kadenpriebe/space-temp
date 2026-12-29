"""Define EPIC reporter splits and extract measurements only through the cutoff."""

import argparse
import hashlib
import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from . import night_epic

CATALOG = Path("results/night/catalog/metadata.csv")
STAGE = 200
LOOKBACK = 4
HORIZON = 4
COLUMNS = ["blot", "x", "y", "z", "size"]
GROUPS = ["ABa", "ABp", "MS", "E", "C", "D", "P"]
SELF = 7 + len(GROUPS) + 1
# L1 and L2 share strain RW10731 and the assayed transcript F47H4.1.
ALIASES = {"f47h4.1": "lsy-27"}


def key(symbol):
    candidate = re.sub(r"\.[a-z]$", "", symbol.lower().strip())
    return ALIASES.get(candidate, candidate)


def assignment(gene, salt):
    digest = hashlib.sha256(f"{salt}|{gene}".encode()).hexdigest()
    return int(digest[:8], 16) % 4


def exposure(row):
    """Either date field can identify the same acquisition session."""
    shared = {f"strain:{row.strain}", f"date:{row.date}"}
    if re.match(r"^\d{8}", row.movie):
        shared.add(f"date:{row.movie[:8]}")
    return shared


def disjoint(train, held):
    blocked = set().union(*(exposure(r) for r in held.itertuples()))
    return train.loc[[exposure(r).isdisjoint(blocked) for r in train.itertuples()]]


def partition(table):
    result = table.copy()
    ok = result.status.eq("eligible")
    held = ok & result.symbol.map(lambda gene: assignment(gene, "epic1") == 0)
    result.loc[held, "status"] = "held"
    dev = disjoint(result[ok & ~held], result[held])
    result.loc[ok & ~held, "status"] = "shared_exposure"
    result.loc[dev.index, "status"] = "development"
    result["fold"] = -1
    result.loc[dev.index, "fold"] = dev.symbol.map(
        lambda gene: assignment(gene, "inner1")
    )
    return result


def split(table, fold=None):
    dev = table[table.status.eq("development")]
    if fold is None:
        train, test = dev, table[table.status.eq("held")]
    else:
        test = dev[dev.fold.eq(fold)]
        train = disjoint(dev[~dev.fold.eq(fold)], test)
    if (
        test.empty
        or train.empty
        or set(train.symbol) & set(test.symbol)
        or len(disjoint(train, test)) != len(train)
    ):
        raise ValueError("Empty or overlapping reporter split")
    return list(train.movie), list(test.movie)


def reason(row):
    if row.movie != row.series or not row.date:
        return "unmatched_record"
    if not re.fullmatch(r"RW\d+", row.strain):
        return "strain"
    if not row.gene or "control" in row.gene.lower():
        return "no_assayed_gene"
    if row.treatment != "none":
        return "treatment"
    if row.construct not in {"Promoter Fusion", "Protein Fusion"}:
        return "construct"
    return ""


def cutoff(content, minimum=STAGE):
    """Only names and frame numbers enter the staging decision."""
    clock = pd.read_csv(
        io.BytesIO(content), usecols=["cell", "time"], keep_default_na=False
    )
    n = clock.loc[clock.cell.ne("")].groupby("time").cell.nunique()
    candidates = n[n >= minimum]
    return None if candidates.empty else int(candidates.index[0])


def window(content, first, last):
    """The release is cell-ordered. Filter on frame before parsing measurements."""
    stream = io.BytesIO(content)
    header = next(stream)
    if not header.startswith(b"cellTime,cell,time,"):
        raise ValueError("Unexpected CD format")
    rows = [line for line in stream if first <= int(line.split(b",", 3)[2]) <= last]
    return pd.read_csv(
        io.BytesIO(header + b"".join(rows)),
        usecols=["cell", "time", *COLUMNS],
        keep_default_na=False,
    )


def normalize(x):
    return (x - x.mean(axis=0)) / np.maximum(1e-7, x.std(axis=0))


def frame_features(frame, center, scale):
    """Use all nuclei at the given frame, before checking their later fate."""
    xyz = normalize(frame[["x", "y", "z"]].to_numpy(float))
    sizes = normalize(frame["size"].to_numpy(float))
    signal = (frame.blot.to_numpy(float) - center) / scale
    compressed = np.arcsinh(signal)
    groups = [
        next((i for i, g in enumerate(GROUPS) if s.startswith(g)), len(GROUPS))
        for s in frame.index
    ]
    parts = [
        compressed,
        rankdata(signal) / len(signal),
        xyz,
        np.linalg.norm(xyz, axis=1),
        sizes,
        np.eye(len(GROUPS) + 1)[groups],
    ]
    distances = cdist(xyz, xyz)
    np.fill_diagonal(distances, np.inf)
    near = np.argsort(distances, axis=1, kind="stable")[:, :12]
    d = np.take_along_axis(distances, near, axis=1)
    for k in (4, 12):
        values = compressed[near[:, :k]]
        parts.extend(
            [
                values.mean(axis=1),
                values.std(axis=1),
                np.median(values, axis=1),
                d[:, :k].mean(axis=1),
            ]
        )
    return np.column_stack(parts), signal


@dataclass
class Movie:
    name: str
    gene: str
    cut: int
    center: float
    scale: float
    ids: np.ndarray
    x: np.ndarray
    signal: np.ndarray


def observe(prefix, name, gene, cut):
    if not prefix.time.between(cut - LOOKBACK, cut).all():
        raise ValueError("Unexpected future or past frame in prefix")
    if prefix.cell.eq("").any() or prefix.duplicated(["time", "cell"]).any():
        return "invalid_names"
    if not np.isfinite(prefix[COLUMNS].to_numpy(float)).all():
        return "invalid_measurement"
    frames = [
        prefix[prefix.time.eq(t)].set_index("cell").sort_index()
        for t in range(cut - LOOKBACK, cut + 1)
    ]
    ids = np.array(sorted(set.intersection(*(set(f.index) for f in frames))))
    if not len(ids) or min(map(len, frames)) <= 12:
        return "no_history"
    low, center, high = np.percentile(frames[-1].blot, [25, 50, 75])
    scale = high - low
    if scale <= 0:
        return "invalid_scale"
    observations, brightness = [], []
    for frame in frames:
        x, signal = frame_features(frame, center, scale)
        idx = frame.index.get_indexer(ids)
        observations.append(x[idx])
        brightness.append(signal[idx])
    return Movie(
        name,
        gene,
        cut,
        center,
        scale,
        ids,
        np.stack(observations, axis=1),
        np.stack(brightness, axis=1),
    )


def load(path, catalog=CATALOG):
    metadata = pd.read_csv(catalog, dtype=str, keep_default_na=False)
    if metadata.movie.duplicated().any():
        raise ValueError("Duplicate metadata")
    rows, movies, seen = [], {}, set()
    with zipfile.ZipFile(night_epic.fetch(path)) as archive:
        names = sorted(
            n[2:-4]
            for n in archive.namelist()
            if not re.search(r"pha-?4|af16", n, flags=re.IGNORECASE)
        )
        if names != list(metadata.movie):
            raise ValueError("Mismatch between catalogue and archive")
        for row in metadata.itertuples():
            gene = key(row.gene)
            audit = {
                "movie": row.movie,
                "symbol": gene,
                "strain": row.strain,
                "date": row.date,
                "fusion": row.construct.split(" ")[0].lower(),
                "cutoff": -1,
                "forecast_n": 0,
                "status": reason(row),
            }
            rows.append(audit)
            if audit["status"]:
                continue
            raw = archive.read(f"CD{row.movie}.csv")
            cut = cutoff(raw)
            if cut is None:
                audit["status"] = "below_stage"
                continue
            audit["cutoff"] = cut
            prefix = window(raw, cut - LOOKBACK, cut)
            movie = observe(prefix, row.movie, gene, cut)
            if isinstance(movie, str):
                audit["status"] = movie
                continue
            data = prefix.sort_values(["time", "cell"]).drop(columns=["time"])
            digest = hashlib.sha256(data.to_csv(index=False).encode()).hexdigest()
            if digest in seen:
                raise ValueError(f"Duplicate histories for {row.movie}")
            seen.add(digest)
            movies[row.movie] = movie
            audit.update(forecast_n=len(movie.ids), status="eligible")
    table = partition(pd.DataFrame(rows))
    return table, {
        name: movies[name]
        for name in table.loc[table.status.isin(["development", "held"]), "movie"]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=night_epic.DEFAULT)
    parser.add_argument("--out", type=Path, default=Path("runs/night/catalog"))
    args = parser.parse_args()
    table, _ = load(args.data)
    args.out.mkdir(exist_ok=True, parents=True)
    table.to_csv(args.out / "roster.csv", index=False)
    counts = []
    for fold in [0, 1, 2, 3, None]:
        train, test = split(table, fold)
        for role, names in [("train", train), ("evaluate", test)]:
            sel = table[table.movie.isin(names)]
            counts.append(
                {
                    "fold": fold if fold is not None else "final",
                    "role": role,
                    "genes": sel.symbol.nunique(),
                    "movies": len(names),
                    "forecast_n": sel.forecast_n.sum(),
                }
            )
    summary = pd.DataFrame(counts)
    summary.to_csv(args.out / "splits.csv", index=False)
    print(table.status.value_counts().to_string())
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
