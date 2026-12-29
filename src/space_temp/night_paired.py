"""Transfer RNA-only protein forecasts from Sprox-seq to paired SpatialGlue sections."""

import argparse
import tarfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import download, external, links
from .cognate_control import DIRECT, tiles
from .sweep_links import predict
from .transfer import ranks

SECTIONS = {
    "A1_TNSL": ("tonsil", "GSM8195495", "GSM8195499"),
    "D1_TNSL": ("tonsil", "GSM8195497", "GSM8195501"),
    "A1_LN": ("lymph_node", "GSM8195494", "GSM8195498"),
    "D1_LN": ("lymph_node", "GSM8195496", "GSM8195500"),
}
# Six supplementary H5ADs extend the original two protein checksums.
SUPPLEMENT = {
    "GSM8195494_A1_LN.h5ad": "afa373498a0787c6025844ffded564c7d338515d0c7f51c59e43b7562090645a",
    "GSM8195495_A1_TNSL.h5ad": "730925e7389dd061adc6ad3d96d5bbb95e5314984c207acc593f43676c0492eb",
    "GSM8195496_D1_LN.h5ad": "fc70286671c1bd03d6d087d113151a67add53a70b53d49fac7dd8c47713d5d61",
    "GSM8195497_D1_TNSL.h5ad": "5de74dd8c6470ff94b222670426c09a7e636ce33034615bc40a501b090bef03e",
    "GSM8195498_A1_LN_Protein.h5ad": "5cb467c05c0878b7034e6748b8bd7f1ab8a3c44436f37ae1510a9dbaa6852574",
    "GSM8195500_D1_LN_Protein.h5ad": "0429b563804c7738b413f0f4d1c8e9641017f9439c411145a66465215730d629",
}
GENES = tuple(links.genes)
PENALTY = 0.005
CONTROLS = ("local", "direct", "direct_smooth", "direct_ridge")
WIDTHS = (0.69, 1.45, 2.75)


def files():
    """Return the GEO supplementary names and mandatory SHA-256 checksums."""
    known = download.manifest() | SUPPLEMENT
    names = ["stonsil.tar"]
    for section, (_, rna, protein) in SECTIONS.items():
        names.extend([f"{rna}_{section}.h5ad", f"{protein}_{section}_Protein.h5ad"])
    return {name: known[name] for name in names}


def path_for(data, name, extra=None):
    if extra is not None and name in SUPPLEMENT:
        return Path(extra) / name
    return Path(data) / name


def sources(data, extra=None, fetch=False):
    rows = []
    for name, digest in files().items():
        path = path_for(data, name, extra)
        if fetch:
            path.parent.mkdir(parents=True, exist_ok=True)
            download.fetch(path, digest)
        else:
            download.verify_file(path, digest)
        rows.append((name, download.source(name), digest, path.stat().st_size))
    return pd.DataFrame(rows, columns=["filename", "url", "sha256", "bytes"])


def read_matrix(path, names):
    """Read only requested dense H5AD columns, preserving caller order."""
    names = pd.Index(names)
    if not names.is_unique or len(names) == 0:
        raise ValueError("Request distinct, nonempty feature names")
    with h5py.File(path, "r") as h:
        obs = pd.Index(h["obs/_index"].asstr()[:])
        xy = h["obsm/spatial"][:].astype(float)
        labels = pd.Index(h["var/_index"].asstr()[:])
        if not obs.is_unique or not labels.is_unique:
            raise ValueError("Duplicate barcodes or feature names")
        cols = labels.get_indexer(names)
        if (cols < 0).any():
            raise ValueError(f"Missing features: {names[cols < 0].tolist()}")
        if h["X"].shape != (len(obs), len(labels)):
            raise ValueError("H5AD axis length does not match annotations")
        order = np.argsort(cols)
        x = h["X"][:, cols[order]][:, np.argsort(order)].astype(float)
    if xy.shape != (len(obs), 2) or len(np.unique(xy, axis=0)) != len(obs):
        raise ValueError("Expected one distinct position per spot")
    if not np.isfinite(x).all() or not np.isfinite(xy).all():
        raise ValueError("Nonfinite measurements or positions")
    return obs, xy, x


def load_rna(data, section, genes=GENES, *, extra=None):
    """Read barcodes, positions and requested scaled RNA columns. No proteins."""
    _, accession, _ = SECTIONS[section]
    name = f"{accession}_{section}.h5ad"
    path = path_for(data, name, extra)
    download.verify_file(path, files()[name])
    return read_matrix(path, genes)


def aligned_targets(path, obs, xy):
    protein_obs, protein_xy, y = read_matrix(path, external.names)
    indices = protein_obs.get_indexer(obs)
    if len(obs) != len(protein_obs) or not obs.is_unique or np.any(indices < 0):
        raise ValueError("Barcodes differ between assays")
    if not np.array_equal(protein_xy[indices], xy):
        raise ValueError("Coordinates differ after barcode alignment")
    return y[indices]


def load_targets(data, section, obs, xy, *, extra=None):
    _, _, accession = SECTIONS[section]
    name = f"{accession}_{section}_Protein.h5ad"
    path = path_for(data, name, extra)
    download.verify_file(path, files()[name])
    return aligned_targets(path, obs, xy)


def load_external(data, section, genes=GENES, *, extra=None):
    """Return xy, requested RNA columns, seven antibody signals in RNA spot order."""
    obs, xy, x = load_rna(data, section, genes, extra=extra)
    return xy, x, load_targets(data, section, obs, xy, extra=extra)


def design(xy, x):
    """Only rank features. No logs of the signed, scaled H5AD expression values."""
    if (
        len(xy) < 5
        or x.shape != (len(xy), len(GENES))
        or len(np.unique(xy, axis=0)) != len(xy)
    ):
        raise ValueError("Need five or more distinct spots with the original RNA panel")
    tree = cKDTree(xy)
    q = ranks(x)
    four = tree.query(xy, k=5)[1][:, 1:]
    dist, idx = tree.query(xy, k=min(60, len(xy)))
    dist = dist[:, 1:] / np.median(dist[:, 1])
    other = q[idx[:, 1:]]
    means = []
    for width in WIDTHS:
        weights = np.exp(-0.5 * (dist / width) ** 2)
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
        means.append(np.einsum("nk,nkp->np", weights, other))
    return {
        "local": q,
        "four": np.column_stack([q, q[four].mean(axis=1)]),
        "multiscale": np.column_stack([q, *means]),
    }


def source_fit(data):
    """Encode each source section separately and give each donor half the weight."""
    archive = Path(data) / "stonsil.tar"
    download.verify_file(archive, files()[archive.name])
    encoded = []
    with tarfile.open(archive) as z:
        for section in ("A1", "B1", "D1"):
            xy, x, y = links.rna(z, section)
            encoded.append((design(xy, x), ranks(y[:, external.cols])))
    # predict() gives equal weight to each block. Repeat the D1 reference once.
    return [*encoded, encoded[-1]]


def forecast(train, xy, x):
    """Fit on Sprox-seq inputs and outcomes only. No external protein argument."""
    observed = design(xy, x)
    predictions = {
        name: predict(train, [observed], (name, PENALTY))[0] for name in observed
    }
    multi = observed["multiscale"]
    n = len(GENES)
    matched = np.zeros(n, dtype=bool)
    direct = []
    smoothed = []
    fitted = []

    def restricted(mask, j):
        cond = np.tile(mask, 1 + len(WIDTHS))
        arms = [({"m": z["multiscale"][:, cond]}, y[:, j]) for z, y in train]
        return predict(arms, [{"m": multi[:, cond]}], ("m", PENALTY))[0]

    for j, marker in enumerate(external.markers):
        own = np.isin(GENES, DIRECT[marker])
        matched |= own
        direct.append(observed["local"][:, own].mean(axis=1))
        smoothed.append(multi[:, np.tile(own, 1 + len(WIDTHS))].mean(axis=1))
        fitted.append(restricted(own, slice(j, j + 1)))
    predictions["direct"] = np.column_stack(direct)
    predictions["direct_smooth"] = np.column_stack(smoothed)
    predictions["direct_ridge"] = np.column_stack(fitted)
    predictions["omit_matched"] = restricted(~matched, slice(None))
    return predictions


def correlations(a, b, blocks=None):
    def centered(v):
        q = ranks(v)
        if blocks is None:
            return q
        sums = np.zeros((blocks.max() + 1, q.shape[1]))
        np.add.at(sums, blocks, q)
        return q - sums[blocks] / np.bincount(blocks)[blocks, None]

    left, right = centered(a), centered(b)
    scale = np.linalg.norm(left, axis=0) * np.linalg.norm(right, axis=0)
    if (scale == 0).any():
        raise ValueError("Constant ranks would change the scored panel")
    return (left * right).sum(axis=0) / scale


def evaluate(data, extra=None):
    train = source_fit(data)
    pending = {}
    for section in SECTIONS:
        obs, xy, x = load_rna(data, section, extra=extra)
        pending[section] = (obs, xy, forecast(train, xy, x))
    # No target matrix is opened by the predictor. Finish all four forecasts first.
    rows = []
    for section, (obs, xy, estimates) in pending.items():
        y = load_targets(data, section, obs, xy, extra=extra)
        blocks = tiles(xy)
        for method, pred in estimates.items():
            scores = correlations(pred, y)
            within = correlations(pred, y, blocks)
            for j, marker in enumerate(external.markers):
                rows.append(
                    (
                        SECTIONS[section][0],
                        section,
                        len(obs),
                        method,
                        marker,
                        scores[j],
                        within[j],
                    )
                )
    return pd.DataFrame(
        rows,
        columns=[
            "tissue",
            "section",
            "spots",
            "model",
            "protein",
            "rho",
            "within_tile",
        ],
    )


def summarize(frame):
    metrics = ["rho", "within_tile"]
    sections = frame.groupby(["tissue", "section", "model"], as_index=False)[
        metrics
    ].median()
    by_protein = frame.groupby(["tissue", "model", "protein"], as_index=False)[
        metrics
    ].mean()
    summary = by_protein.groupby(["tissue", "model"], as_index=False)[metrics].median()
    return {"targets": frame, "sections": sections, "summary": summary}


def decision(summary, sections):
    def margin(frame):
        s = frame.set_index("model").rho
        return s["multiscale"] - s.loc[list(CONTROLS)].max()

    pooled = margin(summary[summary.tissue == "tonsil"])
    both = [
        margin(f) for _, f in sections[sections.tissue == "tonsil"].groupby("section")
    ]
    if len(both) != 2:
        raise ValueError("Expected both external tonsil sections")
    return pooled >= 0.02 and min(both) > 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument(
        "--extra", type=Path, help="Separate folder for the six additional files"
    )
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Download missing inputs and verify checksums",
    )
    p.add_argument("--out", type=Path, default=Path("runs/night/paired"))
    args = p.parse_args()
    manifest = sources(args.data, args.extra, args.fetch)
    results = summarize(evaluate(args.data, args.extra))
    results["sources"] = manifest
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in results.items():
        table.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    print(results["summary"].to_string(index=False))
    print(
        "Primary threshold passed",
        bool(decision(results["summary"], results["sections"])),
    )


if __name__ == "__main__":
    main()
