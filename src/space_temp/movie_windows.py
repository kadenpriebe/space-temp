"""Build time-indexed neighborhoods for the live reporter forecast."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .temporal import perturbations as pm
from .temporal.get_tracks import FILES, verify

HISTORY = 20
HORIZON = 20
K = 5


@dataclass
class Window:
    movie: str
    session: str
    series: str
    begin: int
    x: np.ndarray
    y: np.ndarray
    seen: int


def group(movie):
    if movie.startswith("t20"):
        return movie[1:9], "original"
    code = pm.acquisition(movie)
    if code == "WKS220":
        return "WKS220", "WKS220"
    # The rnd432 code points to a rnd423 image taken in the same session.
    return ("rnd423" if code == "rnd432" else code), "ablation"


def surroundings(features, xyz):
    """Apply the neighborhood mean from NicheDescriptor before its affine projection."""
    n = len(features)
    if n < 2:
        return features
    dist = torch.cdist(xyz, xyz) ** 2
    dist = dist + torch.eye(n, device=xyz.device, dtype=xyz.dtype) * 1e12
    d, j = torch.topk(dist, min(K, n - 1), dim=1, largest=False)
    w = 1 / (1 + d)
    w = w / (w.sum(dim=1, keepdim=True) + 1e-8)
    return (w.unsqueeze(-1) * features[j]).sum(dim=1)


def frame_data(field, scale, seed):
    xyz = np.array(list(field)) * scale
    measurements = np.array(list(field.values()))
    intensity = measurements[:, 0] / measurements[:, 1]
    features = np.column_stack(
        [
            intensity,
            np.log(measurements[:, 1] / np.median(measurements[:, 1])),
            xyz[:, 2] / 50,
        ]
    )
    # For the shuffled control, reassign entire summaries before checking track lengths.
    near = surroundings(
        torch.tensor(features, dtype=torch.float32),
        torch.tensor(xyz, dtype=torch.float32),
    ).numpy()
    shuffled = near[np.random.default_rng(seed).permutation(len(near))]
    table = np.hstack((features, near, shuffled))
    return dict(zip(field, table, strict=True)), float(np.median(intensity))


def observed_window(frames, edges, begin):
    """No trajectories or labels past the cutoff are needed."""
    cutoff = begin + HISTORY
    if any(t not in frames for t in range(begin, cutoff + 1)):
        return None
    norm = frames[cutoff][1]
    if norm <= 0:
        return None
    observations = []
    for p in sorted(frames[begin][0]):
        points, _ = pm._follow(edges, (begin, p), cutoff)
        if points is None or any(
            q not in frames[begin + i][0] for i, q in enumerate(points)
        ):
            continue
        x = np.stack([frames[begin + i][0][q] for i, q in enumerate(points)])
        x[:, ::3] /= norm
        observations.append((points[-1], x))
    return observations, norm


def build(movie, doc):
    session, series = group(movie)
    scale = np.array([doc["image_resolution"][key] for key in ["x_um", "y_um", "z_um"]])
    if not 11.9 <= doc["image_resolution"]["t_m"] <= 12.1:
        raise ValueError("Frame interval incompatible")
    fields = pm._signals(doc, range(101))
    frames = {
        t: frame_data(values, scale, t + 9091) for t, values in fields.items() if values
    }
    # _follow stops at the cutoff. A link beginning at the cutoff is never consulted
    # by observed_window, even if the full recording is loaded in memory.
    edges = pm._edges(doc, 100)
    for begin in range(0, 61, 2):
        cutoff = begin + HISTORY
        target = cutoff + HORIZON
        observed = observed_window(frames, edges, begin)
        if observed is None:
            continue
        histories, norm = observed
        xx, yy = [], []
        for point, x in histories:
            path, _ = pm._follow(edges, (cutoff, point), target)
            if path is None or path[-1] not in fields[target]:
                continue
            total, volume = fields[target][path[-1]]
            xx.append(x)
            yy.append(total / volume / norm)
        if not xx:
            continue
        x, y = np.stack(xx), np.array(yy)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Nonfinite data in movie window")
        yield Window(movie, session, series, begin, x, y, len(histories))


def load(training: Path, data: Path):
    windows = []
    for name in sorted([*FILES, *pm.RECORDINGS]):
        if name in FILES:
            content = (training / name).read_bytes()
            verify(name, content)
        else:
            content = (data / name).read_bytes()
            pm.verify(name, content)
        rows = list(build(Path(name).stem, json.loads(content)))
        # Only movies with the fixed early evaluation window enter this experiment.
        if rows and rows[0].begin == 0:
            windows.extend(rows)
    return windows
