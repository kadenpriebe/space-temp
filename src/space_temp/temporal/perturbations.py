"""Read Kok’s additional organoid movies with a strict four-hour observation boundary."""

import argparse
import hashlib
import itertools
import json
import struct
import urllib.request
import zipfile
import zlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .forecast import FRAMES
from .get_tracks import FILES, URL

CUTOFF, TARGET = FRAMES[-2:]
PREFIX = "Tracked data/"


@dataclass(frozen=True)
class Recording:
    folder: str
    condition: str
    offset: int
    size: int
    sha256: str

    def member(self, name):
        return PREFIX + self.folder + "/" + name


# The authors' .autlist files assign experimental conditions. Offsets are
# ZIP local headers, sizes count compressed bytes, hashes cover extracted AUT.
ABLATION = "Axin2 ablation"
PALBO = "Axin2 ablation Palbociclib"
PERTURB = "IWP2, Chir, WntCond"
RECORDINGS = {
    "rnd351xy03.aut": Recording(
        ABLATION,
        "ablation",
        4952906704,
        74239,
        "d60f9031bec219822318a22a600abfef2d142f1281e51ed2f4d40a3659cd1535",
    ),
    "rnd384xy04.aut": Recording(
        ABLATION,
        "ablation",
        4952981015,
        90173,
        "e6ba10f0805b8e215466c7fcde679df23ac92ea9ed5e3e73a4503b9d15ed6f62",
    ),
    "rnd420xy04.aut": Recording(
        ABLATION,
        "ablation",
        4953071260,
        132145,
        "6ff79f72da8d681593cc19be4ce7a3e97dc8b1196fe13dd21b1c15b051f2f16c",
    ),
    "rnd420xy07.aut": Recording(
        ABLATION,
        "ablation",
        4953203477,
        134089,
        "70612966c4267a74ce71b112881221a396ffe112929aebe606f5089014943b8b",
    ),
    "rnd423xy01.aut": Recording(
        ABLATION,
        "ablation",
        4953337638,
        110337,
        "70fecba0c087e3885355cd71d95b6096960deb3fcd14d6cd157e2f9651ac5572",
    ),
    "rnd432xy03.aut": Recording(
        ABLATION,
        "ablation",
        4953448047,
        38564,
        "0ec88cd68034da9c507dda2d2850e00a280765cd8c1f73d7ac38ed6e27a8d619",
    ),
    "rnd459xy07.aut": Recording(
        PALBO,
        "ablation_palbociclib",
        4953486753,
        122424,
        "3271546a10fca83a99610d1f2d673dd2a2cd6ba65d8292a56c2ab9ffa5929003",
    ),
    "rnd459xy08.aut": Recording(
        PALBO,
        "ablation_palbociclib",
        4953609261,
        218459,
        "3adb5950085bf92c92965e57386c39d7e7699427e31c1ce026020bdd6fd7cf70",
    ),
    "rnd462xy05.aut": Recording(
        PALBO,
        "ablation_palbociclib",
        4953827804,
        88361,
        "c7326665501908113c9c69fa4b7c271e298760fe36f1d5c493883c41c15e67f8",
    ),
    "rnd469xy08.aut": Recording(
        PALBO,
        "ablation_palbociclib",
        4953916249,
        54452,
        "b5233d13d27645e6ab3a9727c614f0744c96daee8d487313d27ca9513344e5e0",
    ),
    "WKS220_xy06.aut": Recording(
        PERTURB,
        "IWP2",
        5026822422,
        646213,
        "23247dc11c8c1e2db2c04bc7b7522d0b20192086e0efef53aa43217b74306347",
    ),
    "WKS220_xy07.aut": Recording(
        PERTURB,
        "IWP2",
        5027468713,
        39505,
        "4ea79f79cd241e488504b97f56b18bfeb8c0f2d83d6313e5feb64c8ebd3c2fe0",
    ),
    "WKS220_xy10.aut": Recording(
        PERTURB,
        "IWP2",
        5027508296,
        37508,
        "e065cb96f1fa7f610448c8bcfaec9cd5dfd6621896f3ad9bde7c7b1b574f39c7",
    ),
    "WKS220_xy11.aut": Recording(
        PERTURB,
        "CHIR",
        5027545882,
        48484,
        "73ee429495e2e2ff97561e8b35e626e9c1b55fc41e04caaa1dafc0fa65ee0d00",
    ),
    "WKS220_xy12.aut": Recording(
        PERTURB,
        "CHIR",
        5027594444,
        81221,
        "7aa59288be76d82c529db105104ba39cfc774576a59cc2f4984e8c45ecc62ea3",
    ),
    "WKS220_xy14.aut": Recording(
        PERTURB,
        "CHIR",
        5027675743,
        56559,
        "b4193710537cdb9d40d491b52a205d5f94c73f5b9f5460938e1c5d72717a87a4",
    ),
    "WKS220_xy16.aut": Recording(
        PERTURB,
        "WntCond",
        5027732380,
        75293,
        "cff13fa4879ffa19e8edb10fb55b5906b2cf0e9dd9a2365a1e6a9a6bcf2cf471",
    ),
    "WKS220_xy18.aut": Recording(
        PERTURB,
        "WntCond",
        5027807751,
        51693,
        "de8b144d68988db4573e853ab7e3bba02c88155776fc393587002a69147a7397",
    ),
    "WKS220_xy19.aut": Recording(
        PERTURB,
        "WntCond",
        5027859522,
        81269,
        "d0803a346d064ac5d7f52ce1f92926e27eddccf0ed8df50e519565a7c5e6ca2c",
    ),
}


def acquisition(stem):
    """A conservative filename grouping. The prefix does not identify a donor."""
    return stem.split("xy")[0].rstrip("_")


def verify(name, content):
    if hashlib.sha256(content).hexdigest() != RECORDINGS[name].sha256:
        raise ValueError(f"Checksum mismatch for {name}")


def unpack(chunk, start, name):
    spec = RECORDINGS[name]
    i = spec.offset - start
    if i < 0 or i + 30 > len(chunk) or chunk[i : i + 4] != b"PK\x03\x04":
        raise ValueError(f"Missing ZIP header for {name}")
    if struct.unpack_from("<H", chunk, i + 8)[0] != zipfile.ZIP_DEFLATED:
        raise ValueError("Expected compressed AUT file")
    name_len, extra_len = struct.unpack_from("<HH", chunk, i + 26)
    if chunk[i + 30 : i + 30 + name_len].decode() != spec.member(name):
        raise ValueError(f"Unexpected archive path for {name}")
    payload = i + 30 + name_len + extra_len
    data = zlib.decompress(chunk[payload : payload + spec.size], -15)
    verify(name, data)
    return data


def fetch(archive=None):
    """Download two small ZIP ranges, or read the same members from a local ZIP."""
    if archive is not None:
        with zipfile.ZipFile(archive) as source:
            data = {}
            for name, spec in RECORDINGS.items():
                item = source.read(spec.member(name))
                verify(name, item)
                data[name] = item
            return data
    data = {}
    for group in (False, True):
        batch = {n: r for n, r in RECORDINGS.items() if (r.folder == PERTURB) == group}
        start = min(r.offset for r in batch.values())
        end = max(r.offset + r.size for r in batch.values()) + 256
        req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(req, timeout=90) as response:
            span = response.headers.get("Content-Range", "")
            if response.status != 206 or not span.startswith(f"bytes {start}-{end}/"):
                raise ValueError("Range unavailable. Pass a local ZIP with --archive.")
            chunk = response.read(end - start + 1)
        if len(chunk) != end - start + 1:
            raise ValueError("Incomplete ZIP byte range")
        for name in batch:
            data[name] = unpack(chunk, start, name)
    return data


def ensure_files(directory, archive=None):
    directory.mkdir(parents=True, exist_ok=True)
    missing = []
    for name in RECORDINGS:
        path = directory / name
        if path.exists():
            verify(name, path.read_bytes())
        else:
            missing.append(name)
    if missing:
        items = fetch(archive)
        for name in missing:
            with (directory / name).open("xb") as handle:
                handle.write(items[name])


def _point(record):
    return (record["_time_point_number"], tuple(record[axis] for axis in "xyz"))


def _edges(doc, through):
    """Collect observed links only. V2 child tracks stay separate after division."""
    outgoing = defaultdict(set)
    incoming = defaultdict(set)
    if doc["version"] == "v1":
        for link in doc["links"]["links"]:
            if (
                max(link[k]["_time_point_number"] for k in ("source", "target"))
                > through
            ):
                continue
            left, right = sorted((_point(link["source"]), _point(link["target"])))
            if right[0] == left[0] + 1:
                outgoing[left].add(right)
                incoming[right].add(left)
    elif doc["version"] == "v2":
        for track in doc["tracks"]:
            t0 = track["time_point_start"]
            if t0 >= through:
                continue
            points = track["coords_xyz_px"][: through + 1 - t0]
            for t, (a, b) in enumerate(itertools.pairwise(points), t0):
                left, right = (t, tuple(a)), (t + 1, tuple(b))
                outgoing[left].add(right)
                incoming[right].add(left)
    else:
        raise ValueError("Unsupported AUT format")
    return outgoing, incoming


def _follow(edges, start, through):
    """Stop at the first branch, merge or tracking interruption."""
    outgoing, incoming = edges
    positions = [start[1]]
    node = start
    while node[0] < through:
        targets = outgoing.get(node, ())
        if not targets:
            return None, "ended_or_missing_link"
        if len(targets) > 1:
            return None, "division_or_branch"
        node = next(iter(targets))
        if len(incoming[node]) != 1:
            return None, "merged"
        positions.append(node[1])
    return positions, "ok"


def _signals(doc, times):
    """Read intensity and volume at the requested frames only, ignoring corrections."""
    frames = {t: {} for t in times}

    def add(t, p, total, n):
        if total is None or not n or n <= 0 or not np.isfinite(total / n):
            return
        if p in frames[t]:
            raise ValueError("Duplicate tracked position")
        frames[t][p] = (total, n)

    if doc["version"] == "v1":
        for node in doc["links"]["nodes"]:
            if node["id"]["_time_point_number"] in frames:
                t, p = _point(node["id"])
                add(t, p, node.get("intensity"), node.get("intensity_volume"))
    elif doc["version"] == "v2":
        for frame in doc["positions"]:
            t = frame["time_point"]
            if t not in frames:
                continue
            meta = frame["position_meta"]
            if "intensity" not in meta or "intensity_volume" not in meta:
                continue
            for pt, v, n in zip(
                frame["coords_xyz_px"],
                meta["intensity"],
                meta["intensity_volume"],
                strict=True,
            ):
                add(t, tuple(pt), v, n)
    else:
        raise ValueError("Unsupported AUT format")
    return frames


def _median(field):
    return float(np.median([v / n for v, n in field.values()])) if field else 0.0


def observed(doc, name):
    """Prepare a sanitized V2 prefix, eligible rows and a cutoff-only audit."""
    scale = {k: doc["image_resolution"][k] for k in ("x_um", "y_um", "z_um", "t_m")}
    if not 11.9 <= scale["t_m"] <= 12.1:
        raise ValueError("Expected a nominal 12-minute acquisition")
    movie = Path(name).stem
    meta = {
        "movie": movie,
        "acquisition": acquisition(movie),
        "condition": RECORDINGS[name].condition,
    }
    field = _signals(doc, range(CUTOFF + 1))
    current = field[CUTOFF]
    norm = _median(current)
    stats = dict(
        meta,
        version=doc["version"],
        minutes=scale["t_m"],
        beacon_frame=",".join(
            str(t) for t in range(CUTOFF + 1) if str(t) in doc.get("beacons", {})
        ),
        measured_frames=sum(bool(f) for f in field.values()),
        start_n=len(field[0]),
        cutoff_n=len(current),
        linked_n=0,
        forecast_n=0,
        dense_n=0,
    )
    xyz = np.array([scale[k + "_um"] for k in "xyz"])
    frame_data = []
    for t, frame in field.items():
        frame_data.append(
            {
                "time_point": t,
                "coords_xyz_px": list(frame),
                "position_meta": {
                    "intensity": [v for v, _ in frame.values()],
                    "intensity_volume": [n for _, n in frame.values()],
                },
            }
        )
    visible = {
        "version": "v2",
        "image_resolution": scale,
        "positions": frame_data,
        "tracks": [],
    }
    links = _edges(doc, CUTOFF)
    rows = []
    if norm <= 0:
        stats["status"] = "no_cutoff_scale"
        return visible, rows, stats
    coords = np.array(list(current)) * xyz
    values = np.array([v / n for v, n in current.values()]) / norm
    for start in sorted(field[0]):
        points, _ = _follow(links, (0, start), CUTOFF)
        if points is None:
            continue
        stats["linked_n"] += 1
        if any(points[t] not in field[t] for t in FRAMES[:-1]):
            continue
        dense = all(p in field[t] for t, p in enumerate(points))
        signal = {}
        for t in FRAMES[:-1]:
            v, n = field[t][points[t]]
            signal[t] = v / n / norm
        distances = np.linalg.norm(coords - np.array(points[-1]) * xyz, axis=1)
        near = np.argsort(distances, kind="stable")[1:6]
        rows.append(
            dict(
                meta,
                track=len(rows),
                dense=dense,
                start=signal[0],
                mid=signal[10],
                recent1=signal[18],
                recent2=signal[19],
                now=signal[20],
                neighbor=values[near].mean() if len(near) == 5 else np.nan,
                distance=distances[near].mean() if len(near) == 5 else np.nan,
                depth=points[-1][2] * xyz[2],
            )
        )
        visible["tracks"].append({"time_point_start": 0, "coords_xyz_px": points})
    stats["forecast_n"] = len(rows)
    stats["dense_n"] = sum(row["dense"] for row in rows)
    stats["status"] = "ok" if rows else "no_complete_prefix"
    return visible, rows, stats


def _verified(path):
    raw = path.read_bytes()
    verify(path.name, raw)
    return json.loads(raw)


def load_prefix(path):
    """The only feature inputs are the selected times through frame 20."""
    return observed(_verified(path), path.name)


def _outcomes(doc, visible):
    """Resolve forecast rows in original order, retaining a reason for every loss."""
    scale = _median(_signals(visible, [CUTOFF])[CUTOFF])
    if not visible["tracks"]:
        return []
    targets = _signals(doc, [TARGET])[TARGET]
    graph = _edges(doc, TARGET)
    labels = []
    for i, track in enumerate(visible["tracks"]):
        start = (CUTOFF, tuple(track["coords_xyz_px"][CUTOFF]))
        path, status = _follow(graph, start, TARGET)
        label = np.nan
        if path is not None:
            if path[-1] not in targets:
                status = "missing_target"
            else:
                total, volume = targets[path[-1]]
                label = total / volume / scale
        labels.append({"track": i, "status": status, "future": label})
    return labels


def resolve_outcomes(path):
    """Call only after forecasts are frozen. Left join on (movie, track)."""
    doc = _verified(path)
    visible, _, _ = observed(doc, path.name)
    return [dict(movie=path.stem, **row) for row in _outcomes(doc, visible)]


def audit(directory):
    if set(RECORDINGS).intersection(FILES) or {
        r.sha256 for r in RECORDINGS.values()
    }.intersection(v[2] for v in FILES.values()):
        raise ValueError("Duplicate of an original training recording")
    return pd.DataFrame(
        [load_prefix(directory / name)[2] for name in sorted(RECORDINGS)]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/perturbations"))
    parser.add_argument(
        "--archive", type=Path, help="Local Kok ZIP instead of two range requests"
    )
    parser.add_argument("--out", type=Path, default=Path("runs/night/perturbations"))
    args = parser.parse_args()
    ensure_files(args.data, args.archive)
    stats = audit(args.data)
    args.out.mkdir(exist_ok=True, parents=True)
    stats.to_csv(args.out / "prefix.csv", index=False, float_format="%.8f")
    print(stats.to_string(index=False))


if __name__ == "__main__":
    main()
