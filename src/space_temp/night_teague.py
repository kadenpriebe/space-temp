"""Expose cutoff-only Teague live graphs and separately audit linked protein endpoints."""

import argparse
import hashlib
import tempfile
import urllib.request
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.io.matlab import varmats_from_mat

DEFAULT = Path("data/teague")
TRAIN, TEST = "210827", "220928"
DATES = (TRAIN, TEST)
FRAMES = {TRAIN: 254, TEST: 256}
FIELDS = {TRAIN: 4, TEST: 6}
REVISION = "a1e30191aec6373194c8609f1a342915e8c8c773"
BASE = f"https://raw.githubusercontent.com/idse/BMPintegral/{REVISION}/figures/single_cell_history_analysis/data/"
RELEASE = {
    TRAIN: (
        39716341,
        "e1f97b5c48a0814ba42864990e53d74cad57849a52c9f32994a86e2fc72df020",
    ),
    TEST: (
        25001304,
        "d104bcf2eafb25796aa23d5f0b08f2fb06e7226080969526e319435a5cd8d0a9",
    ),
}
LEAD = 6
MARKERS = ("ISL1", "SOX2", "NANOG")
FEATURES = (
    "smad4",
    "h2b",
    "x",
    "y",
    "area",
    "major",
    "minor",
    "circularity",
    "orientation",
    "z",
    "smad4_nuc",
    "smad4_cyt",
    "h2b_ratio",
    "h2b_cyt",
)
STATUSES = (
    "ok",
    "branch",
    "interrupted",
    "unregistered",
    "ambiguous",
    "outside_history",
    "nonfinite",
)


@dataclass(frozen=True)
class Field:
    date: str
    field: int
    well: int
    condition: str
    cutoff: int
    all_cells: tuple[np.ndarray, ...]

    @property
    def movie(self):
        return f"{self.date}_F{self.field:02d}"


@dataclass(frozen=True)
class Graph(Field):
    """Nodes in frame order. Edges index nodes from zero. Source IDs start at one."""

    frame: np.ndarray
    cell_id: np.ndarray
    edges: np.ndarray


@dataclass(frozen=True)
class Window(Field):
    """Rows index unique cells now. Earlier local IDs can differ at every step."""

    frames: np.ndarray
    cell_ids: np.ndarray
    x: np.ndarray

    @property
    def ids(self):
        return self.cell_ids[:, -1]

    @property
    def smad4(self):
        return self.x[:, :, 0]

    @property
    def h2b(self):
        return self.x[:, :, 1]

    @property
    def xy(self):
        return self.x[:, :, 2:4]


@dataclass(frozen=True)
class Outcomes:
    y: np.ndarray
    status: np.ndarray
    verified: np.ndarray


def verify(path, date):
    size, digest = RELEASE[date]
    with path.open("rb") as handle:
        if (
            path.stat().st_size != size
            or hashlib.file_digest(handle, "sha256").hexdigest() != digest
        ):
            raise ValueError(f"Unexpected Teague file for {date}")


def fetch(folder=DEFAULT, date=TRAIN):
    """Fetch only one date. Reject modified files instead of replacing them."""
    size, _ = RELEASE[date]
    path = Path(folder) / f"{date}_lt_withhistories.mat"
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            candidate = Path(tmp) / path.name
            with urllib.request.urlopen(BASE + path.name, timeout=180) as response:
                candidate.write_bytes(response.read(size + 1))
            verify(candidate, date)
            try:
                path.hardlink_to(candidate)
            except FileExistsError:
                pass
    verify(path, date)
    return path


def _payload(folder, date):
    """Unpack the pinned MATLAB LineageTrace data object without running MATLAB."""
    path = fetch(folder, date)
    with path.open("rb") as stream:
        header = stream.read(128)
        stream.seek(0)
        container = loadmat(
            stream, variable_names=["__function_workspace__"], simplify_cells=True
        )
    # MATLAB nests an anonymous MAT stream inside the object workspace.
    # Preserve the first anonymous field rather than overwriting it with the second.
    body = container["__function_workspace__"].tobytes()
    blocks = varmats_from_mat(BytesIO(header + body[8:]))
    nested = loadmat(blocks[0][1], simplify_cells=True)
    data = nested["__function_workspace__"][0, 0].MCOS[0]["arr"]
    channels = tuple(str(c).upper() for c in data[-50])
    if (
        len(data) != 65 + 42 * FIELDS[date]
        or data[-49] != FRAMES[date]
        or data[-48] != "10 min"
        or data[-46] != FIELDS[date]
        or channels != ("H2B", "SMAD4")
    ):
        raise ValueError("Unexpected layout or acquisition clock")
    return data


def _matrix(frame):
    """Preserve all nuclei and missing measurements, with no temporal cleaning."""
    return np.column_stack(
        [
            frame.NCratio[:, 1],
            frame.nucLevel[:, 0],
            frame.XY,
            frame.nucArea,
            frame.nucMajorAxis,
            frame.nucMinorAxis,
            frame.nucCircularity,
            frame.nucOrientation,
            frame.nucZ,
            frame.nucLevel[:, 1],
            frame.cytLevel[:, 1],
            frame.NCratio[:, 0],
            frame.cytLevel[:, 0],
        ]
    )


def _graph(data, date, field, cutoff):
    # For these two pinned workspaces each live position occupies 31 slots.
    # Nodes are frame-ordered and edges stored as compressed sparse rows.
    i = 31 * (field - 1)
    counts = np.asarray(data[i + 2][:cutoff], dtype=int)
    cells = tuple(_matrix(r) for r in data[i + 3][:cutoff])
    if len(cells) != cutoff or not np.array_equal(counts, [len(m) for m in cells]):
        raise ValueError("Live observations and node counts disagree")
    n = int(counts.sum())
    frame, cell = (arr[:n].astype(int) for arr in data[i + 22])
    first = np.r_[0, np.cumsum(counts)[:-1]]
    if not np.array_equal(
        frame, np.repeat(np.arange(1, cutoff + 1), counts)
    ) or not np.array_equal(cell, np.arange(n) - first[frame - 1] + 1):
        raise ValueError("Live node identifiers disagree with the frame tables")
    ptr = data[i + 12][: n + 1].astype(int)
    source = np.repeat(np.arange(n), np.diff(ptr))
    dest = data[i + 11][: ptr[-1]].astype(int)
    # Crucial for pre-cutoff degrees. A second daughter linked in a later
    # frame must not affect who is forecastable now.
    inside = dest < n
    edges = np.column_stack([source[inside], dest[inside]])
    if (edges < 0).any() or (frame[edges[:, 0]] >= frame[edges[:, 1]]).any():
        raise ValueError("Invalid live graph edges")
    condition = str(data[-39][field - 1] if date == TRAIN else data[-39])
    well = field if date == TRAIN else (field - 1) // 3 + 1
    return Graph(date, field, well, condition, cutoff, cells, frame, cell, edges)


def graphs(folder, date, cutoff=None):
    """Raw live data from frame 1 through the requested cutoff, never later."""
    latest = FRAMES[date] - LEAD
    cutoff = latest if cutoff is None else cutoff
    if not 1 <= cutoff <= latest:
        raise ValueError("Request a frame no later than the forecast cutoff")
    data = _payload(folder, date)
    return [_graph(data, date, field, cutoff) for field in range(1, FIELDS[date] + 1)]


def _links(g):
    """Use a link only when consecutive, one-to-one and unbranched."""
    n = len(g.frame)
    u, v = g.edges.T
    degree = np.bincount(u, minlength=n)
    simple = (degree[u] == 1) & (np.bincount(v, minlength=n)[v] == 1)
    simple &= g.frame[v] == g.frame[u] + 1
    prev, following = np.full(n, -1), np.full(n, -1)
    prev[v[simple]] = u[simple]
    following[u[simple]] = v[simple]
    return prev, following, degree


def window(g, hours=2):
    """Keep every distinct cutoff cell with a complete, observed SMAD4 path."""
    if hours not in (2, 4):
        raise ValueError("Use a two- or four-hour history")
    size = 6 * hours + 1
    if size > g.cutoff:
        raise ValueError("Insufficient prefix")
    frames = np.arange(g.cutoff - size + 1, g.cutoff + 1)
    cells = g.all_cells[-size:]
    prev, _, _ = _links(g)
    end = np.flatnonzero(g.frame == g.cutoff)
    nodes = np.full((len(end), size), -1, dtype=int)
    nodes[:, -1] = end
    for col in range(size - 2, -1, -1):
        tail = nodes[:, col + 1]
        valid = tail >= 0
        nodes[valid, col] = prev[tail[valid]]
    ids = g.cell_id[nodes[nodes[:, 0] >= 0]]
    x = np.stack([m[ids[:, k] - 1] for k, m in enumerate(cells)], axis=1)
    keep = np.isfinite(x[:, :, 0]).all(axis=1)
    return Window(
        g.date,
        g.field,
        g.well,
        g.condition,
        g.cutoff,
        cells,
        frames,
        ids[keep],
        x[keep],
    )


def prefixes(folder, date, hours=2):
    """No terminal tracking flags or registration information enter these fields."""
    return [window(g, hours) for g in graphs(folder, date)]


def fingerprint(w):
    """Include all neighbor candidates, frame-local IDs, features and metadata."""
    meta = (w.date, w.field, w.well, w.condition, w.cutoff, FEATURES)
    h = hashlib.sha256(repr(meta).encode())
    for a in (w.frames, w.cell_ids, w.x, *w.all_cells):
        h.update(repr(a.shape).encode())
        h.update(np.asarray(a, dtype="<f8").tobytes())
    return h.hexdigest()


def _anchor_ids(g, w):
    starts = np.r_[0, np.cumsum([len(x) for x in g.all_cells])[:-1]]
    return starts[w.frames - 1] + w.cell_ids - 1


def _registration(data, g):
    """Independently validate every author-supplied history and live-to-fixed pair."""
    if tuple(data[-25][:4]) != ("DAPI", *MARKERS):
        raise ValueError("Unexpected fixed marker order")
    j = g.field - 1
    # Each fixed position occupies 11 slots, after the live positions.
    fixed = data[31 * FIELDS[g.date] + 4 + 11 * j]
    mapping = data[-5][j]
    if len(mapping) != len(fixed.labels):
        raise ValueError("Fixed-cell mapping size mismatch")
    by_live = {}
    for k, cell in enumerate(mapping):
        if cell > 0:
            if cell != int(cell) or cell > len(g.all_cells[-1]):
                raise ValueError("Invalid mapped live ID")
            by_live.setdefault(int(cell), []).append(k)
    known = {}
    first = np.r_[0, np.cumsum([len(x) for x in g.all_cells])[:-1]]
    features = np.concatenate(g.all_cells)
    pairs = []
    for tr in data[-11][j]:
        last = int(tr.CellIdxs[-1])
        if last in known or len(by_live.get(last, ())) != 1:
            raise ValueError("A stored history has no unique live-to-fixed match")
        k = by_live[last][0]
        label = tr.labels if g.date == TRAIN else tr.fixedlabels
        if label != fixed.labels[k] or not np.array_equal(
            tr.fateMarkers, fixed.nucLevel[k], equal_nan=True
        ):
            raise ValueError("Fixed labels or marker assignment disagree")
        idx = first[tr.Time.astype(int) - 1] + tr.CellIdxs.astype(int) - 1
        if (
            tr.Time[0] != 1
            or tr.Time[-1] != g.cutoff
            or not np.array_equal(g.frame[idx], tr.Time)
            or not np.array_equal(g.cell_id[idx], tr.CellIdxs)
            or not np.array_equal(features[idx, 2:4], tr.XY, equal_nan=True)
            or not np.array_equal(features[idx, 0], tr.NCratio[:, 1], equal_nan=True)
        ):
            raise ValueError("Stored history disagrees with the live frame tables")
        pairs.extend(idx[:-1] * len(g.frame) + idx[1:])
        known[last] = bool(tr.verified)
    edges = g.edges[:, 0] * len(g.frame) + g.edges[:, 1]
    if not np.isin(pairs, edges).all():
        raise ValueError("Stored history disagrees with the tracking graph")
    return by_live, known, fixed.nucLevel[:, 1:4]


def _resolve(g, w, registration, roster):
    """One row per original forecast, including every interrupted or unmatched cell."""
    if g.cutoff != w.cutoff + LEAD:
        raise ValueError("Unexpected follow-up interval")
    prev, following, degree = _links(g)
    nodes = _anchor_ids(g, w)
    status = np.full(len(nodes), "ok", dtype="<U20")
    # Include late-discovered branches as failures, never as prefix exclusions.
    status[(prev[nodes[:, 1:]] != nodes[:, :-1]).any(axis=1)] = "branch"
    tip = nodes[:, -1].copy()
    for _ in range(LEAD):
        status[(status == "ok") & (degree[tip] > 1)] = "branch"
        status[(status == "ok") & (following[tip] < 0)] = "interrupted"
        ok = status == "ok"
        tip[ok] = following[tip[ok]]
    by_live, known, markers = registration
    y = np.full((len(nodes), len(MARKERS)), np.nan)
    verified = np.zeros(len(nodes), dtype=bool)
    for row in np.flatnonzero(status == "ok"):
        cell = g.cell_id[tip[row]]
        matches = by_live.get(cell, ())
        if not matches:
            status[row] = "unregistered"
        elif len(matches) != 1:
            status[row] = "ambiguous"
        elif roster == "history" and cell not in known:
            status[row] = "outside_history"
        elif not np.isfinite(markers[matches[0]]).all():
            status[row] = "nonfinite"
        else:
            y[row] = markers[matches[0]]
            verified[row] = known.get(cell, False)
    return Outcomes(y, status, verified)


def resolve(folder, windows, *, roster="history"):
    """Open one date after a cutoff-only roster is established. No dropped rows."""
    if roster not in ("history", "registered"):
        raise ValueError("Unknown endpoint roster")
    windows = list(windows)
    if len({w.date for w in windows}) != 1 or len({w.field for w in windows}) != len(
        windows
    ):
        raise ValueError("Resolve distinct fields from exactly one acquisition date")
    date = windows[0].date
    data = _payload(folder, date)
    return [_match(data, w, roster) for w in windows]


def _match(data, w, roster):
    hrs = (len(w.frames) - 1) // 6
    prefix = _graph(data, w.date, w.field, FRAMES[w.date] - LEAD)
    if fingerprint(window(prefix, hrs)) != fingerprint(w):
        raise ValueError("Forecast roster or observations changed")
    full = _graph(data, w.date, w.field, FRAMES[w.date])
    return _resolve(full, w, _registration(data, full), roster)


def _audit_date(folder, date):
    data = _payload(folder, date)
    prefixes, pairs = [], []
    for field in range(1, FIELDS[date] + 1):
        full = _graph(data, date, field, FRAMES[date])
        prefix = _graph(data, date, field, FRAMES[date] - LEAD)
        registration = _registration(data, full)
        mapping, known, _ = registration
        for hours in (2, 4):
            w = window(prefix, hours)
            key = {
                "movie": w.movie,
                "date": date,
                "field": field,
                "well": w.well,
                "condition": w.condition,
                "hours": hours,
            }
            prefixes.append(
                {
                    **key,
                    "first": w.frames[0],
                    "cutoff": w.cutoff,
                    "cutoff_cells": len(w.all_cells[-1]),
                    "forecast_n": len(w.ids),
                    "sha256": fingerprint(w),
                }
            )
            primary = _resolve(full, w, registration, "history")
            extended = _resolve(full, w, registration, "registered")
            retained = primary.status == "ok"
            if not np.array_equal(
                primary.y[retained], extended.y[retained]
            ) or not np.array_equal(retained, np.isfinite(primary.y).all(axis=1)):
                raise ValueError("Endpoint coverage disagreement")
            counts = {name: int((primary.status == name).sum()) for name in STATUSES}
            if sum(counts.values()) != len(w.ids):
                raise ValueError("Missing follow-up rows")
            pairs.append(
                {
                    **key,
                    "forecast_n": len(w.ids),
                    **counts,
                    "verified_ok": int(primary.verified.sum()),
                    "registered_ok": int((extended.status == "ok").sum()),
                    "final_cells": len(full.all_cells[-1]),
                    "registered_final": sum(
                        len(rows) == 1 for rows in mapping.values()
                    ),
                    "history_final": len(known),
                }
            )
    return prefixes, pairs


def audit(folder):
    """Count only. Endpoint values, identities and trajectories stay local."""
    prefix, pairs = [], []
    for date in DATES:
        p, h = _audit_date(folder, date)
        prefix.extend(p)
        pairs.extend(h)
    table = pd.DataFrame(pairs)
    summary = (
        table.drop(columns=["movie", "field", "well", "condition"])
        .groupby(["date", "hours"], as_index=False)
        .sum()
    )
    return {"prefix": pd.DataFrame(prefix), "pairs": table, "summary": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, default=Path("runs/night/teague"))
    args = parser.parse_args()
    tables = audit(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(args.out / f"{name}.csv", index=False)
    print(tables["summary"].to_string(index=False))


if __name__ == "__main__":
    main()
