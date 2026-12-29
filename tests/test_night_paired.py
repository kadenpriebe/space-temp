import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from space_temp import download, external, sweep_links
from space_temp import night_paired as task
from space_temp.transfer import ranks


class ExternalFiles(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "synthetic.h5ad"
        self.ids = pd.Index(["C", "A", "B"])
        self.xy = np.array([[2, 2], [0, 0], [1, 1]])
        self.values = np.arange(21).reshape(3, 7)
        with h5py.File(self.path, "w") as h:
            h["obs/_index"] = np.array(self.ids, dtype="S")
            h["var/_index"] = np.array(external.names, dtype="S")
            h["obsm/spatial"] = self.xy
            h["X"] = self.values

    def test_h5_subset_and_reorder(self):
        subset = [6, 2, 3, 0]
        obs, xy, x = task.read_matrix(self.path, [external.names[i] for i in subset])
        self.assertTrue(obs.equals(self.ids))
        np.testing.assert_array_equal(xy, self.xy)
        np.testing.assert_array_equal(x, self.values[:, subset])
        for bad in (["x"], ["CD4", "CD4"], []):
            with self.assertRaises(ValueError):
                task.read_matrix(self.path, bad)

    def test_barcode_sort_and_both_failure_modes(self):
        obs = self.ids.sort_values()
        ordered = self.xy[[1, 2, 0]]
        targets = task.aligned_targets(self.path, obs, ordered)
        np.testing.assert_array_equal(targets, self.values[[1, 2, 0]])
        with self.assertRaisesRegex(ValueError, "Coordinates"):
            task.aligned_targets(self.path, obs, self.xy)
        for bad in (
            pd.Index(["C", "D", "B"]),
            pd.Index(["C", "C", "A"]),
            self.ids[:-1],
        ):
            with self.assertRaisesRegex(ValueError, "Barcodes"):
                task.aligned_targets(self.path, bad, self.xy)

    def test_pinned_inputs(self):
        known = task.files()
        self.assertEqual(len(known), 9)
        for name, digest in known.items():
            self.assertRegex(digest, "^[0-9a-f]{64}$")
            self.assertTrue(
                download.source(name).startswith("https://ftp.ncbi.nlm.nih.gov/geo/")
            )
        for name in task.SUPPLEMENT:
            self.assertEqual(task.path_for("base", name, "extra"), Path("extra") / name)


class PairedTransfer(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(469)
        self.xy = rng.normal(size=(75, 2))
        self.rna = rng.normal(size=(75, len(task.GENES)))
        self.protein = rng.normal(size=(75, len(external.names)))

    def test_spatial_design_matches_donor_benchmark(self):
        x = np.abs(self.rna)
        reference = sweep_links.features(self.xy, x)
        a = task.design(self.xy, x)
        for model, previous in [
            ("local", "local/rank"),
            ("four", "spatial/four"),
            ("multiscale", "spatial/rank_three"),
        ]:
            np.testing.assert_allclose(a[model], reference[previous], atol=1e-13)

    def test_scaled_assay_and_rank_invariance(self):
        train = [(task.design(self.xy, self.rna), ranks(self.protein))]
        pred = task.forecast(train, self.xy, self.rna)
        scaled = task.forecast(train, self.xy, 2 * self.rna - 100)
        for key, x in pred.items():
            self.assertEqual(x.shape, (75, 7))
            np.testing.assert_array_equal(x, scaled[key])

    def test_omission_control_excludes_matching_genes_everywhere(self):
        train = [(task.design(self.xy, self.rna), ranks(self.protein))]
        pred = task.forecast(train, self.xy, self.rna)
        perturbed = self.rna.copy()
        idx = [task.GENES.index(g) for g in ("CD3D", "CD3E")]
        perturbed[:, idx] *= -1
        other = task.forecast(train, self.xy, perturbed)
        np.testing.assert_array_equal(other["omit_matched"], pred["omit_matched"])
        for m in ("direct", "direct_smooth", "direct_ridge"):
            np.testing.assert_array_equal(other[m][:, 1:], pred[m][:, 1:])
            self.assertFalse(np.allclose(other[m][:, 0], pred[m][:, 0]))

    def test_spearman_handles_ties(self):
        x = self.rna[:, :7].round()
        scores = task.correlations(x, self.protein)
        for j in range(7):
            self.assertAlmostEqual(
                scores[j], spearmanr(x[:, j], self.protein[:, j]).statistic
            )

    def test_average_each_target_before_median_and_keep_tissues_separate(self):
        rows = []
        for section in task.SECTIONS:
            by_marker = [0.0, 0.1, 0.9] if section.startswith("A") else [0.1, 0.9, 0.0]
            for j, val in enumerate(by_marker):
                for model in (*task.CONTROLS, "multiscale"):
                    rho = val + (0.03 if model == "multiscale" else 0.0)
                    if section.endswith("LN"):
                        rho = -rho
                    rows.append(
                        (task.SECTIONS[section][0], section, model, j, rho, rho)
                    )
        table = pd.DataFrame(
            rows,
            columns=["tissue", "section", "model", "protein", "rho", "within_tile"],
        )
        out = task.summarize(table)
        summary = out["summary"]
        sections = out["sections"]
        self.assertAlmostEqual(
            summary.query("tissue=='tonsil' and model=='local'").rho.item(), 0.45
        )
        self.assertTrue(task.decision(summary, sections))
        sections.loc[
            (sections.section == "A1_TNSL") & (sections.model == "direct"), "rho"
        ] = 0.9
        self.assertFalse(task.decision(summary, sections))


if __name__ == "__main__":
    unittest.main()
