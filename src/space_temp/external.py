"""External assay check on two distinct GEO tonsil sections, donor IDs unknown."""

import h5py
import numpy as np

from . import transfer as tr

names = ["CD3E", "CD4", "CD8A", "MS4A1", "CR2", "CD27", "PDCD1"]
cols = [0, 1, 2, 3, 4, 5, 7]
markers = [tr.panel[i] for i in cols]


def read(path, accession, section, *, undo_transform=False):
    file = f"{accession}_{section}_TNSL_Protein.h5ad"
    dest = path / file
    with h5py.File(dest, "r") as h:
        index = list(h["var/_index"].asstr()[:])
        values = h["X"][:]
        if undo_transform:
            # Sensitivity only. Invert the z-score and log1p, not the raw assay.
            values = np.expm1(values.astype(float) * h["var/std"][:] + h["var/mean"][:])
            values[values < 1e-6] = 0
        return h["obsm/spatial"][:], values[:, [index.index(n) for n in names]]


def visible_fraction(values, j):
    """Remove target j before scaling, cancelling a shared spot-wise multiplier."""
    observed = np.delete(values, j, axis=1)
    sums = observed.sum(axis=1, keepdims=True)
    return np.divide(
        observed, sums, out=np.zeros_like(observed, dtype=float), where=sums > 0
    )
