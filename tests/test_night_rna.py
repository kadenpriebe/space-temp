import contextlib
import io
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from space_temp import night_rna as nr
from space_temp.links import genes
from space_temp.transfer import panel


def synthetic():
    rng = np.random.default_rng(92)
    xy = np.indices((8, 8)).reshape(2, -1).T
    return [
        nr.Section(
            key,
            key[0],
            xy,
            csr_matrix(rng.poisson(2, (64, 40))),
            rng.random((64, len(panel))),
        )
        for key in ("A1", "A2", "D1")
    ]


class NightRNATests(unittest.TestCase):
    def test_normalization_does_not_expose_depth_to_primary(self):
        a = synthetic()[0]
        depth_shift = replace(
            a, counts=a.counts.multiply(np.arange(1, 65)[:, None]).tocsr()
        )
        cols = np.arange(len(genes))
        plain = nr.inputs(a, "rna22", cols)
        np.testing.assert_array_equal(plain, nr.inputs(depth_shift, "rna22", cols))
        self.assertFalse(
            np.array_equal(
                nr.inputs(a, "rna22_depth", cols),
                nr.inputs(depth_shift, "rna22_depth", cols),
            )
        )
        self.assertEqual(plain.shape, (64, 22))

    def test_queries_must_be_masked_and_cannot_affect_each_other(self):
        a, b, d = synthetic()
        cols = np.arange(len(genes))
        with self.assertRaises(ValueError):
            next(nr.predict([a], [b], "rna22", cols))
        b, d = replace(b, y=None), replace(d, y=None)
        spec = ("adaptive_rank", 1.0, 0.002)
        single = dict(nr.predict([a], [b], "rna22", cols, {spec}))[spec][0]
        batch = dict(nr.predict([a], [b, d], "rna22", cols, {spec}))[spec][0]
        np.testing.assert_allclose(batch, single, atol=1e-12)

    def test_basis_does_not_depend_on_query(self):
        rng = np.random.default_rng(701)
        fit = [rng.normal(size=(20, 4)) for _ in range(2)]
        query = rng.normal(size=(8, 4))
        for (scale, x, z), (alt, q, _) in zip(
            nr.kernels(fit, [query]), nr.kernels(fit, [query * 10]), strict=True
        ):
            self.assertEqual(scale, alt)
            self.assertEqual(len(z), 8)
            np.testing.assert_allclose(x, q)

    def test_all_training_validation_blocks_are_separate(self):
        d = synthetic()[-1]
        chunks = nr.blocks([d])
        seen = []

        def check_panel(train):
            self.assertEqual(len(train), 3)
            rows = np.vstack([f.xy for f in train])
            self.assertEqual(len(np.unique(rows, axis=0)), 48)
            seen.extend(f.name for f in train)
            return np.arange(24)

        with (
            patch.object(nr, "wide_panel", side_effect=check_panel),
            patch.object(nr, "PENALTIES", (0.005,)),
            patch.object(nr, "ANCHORS", 12),
        ):
            scores = nr.tune([d], "rna128")
        self.assertEqual(len(scores), 15)
        for f in chunks:
            self.assertEqual(seen.count(f.name), 3)

    def test_wider_gene_panel_keeps_markers_then_selects_structured_signal(self):
        f = synthetic()[0]
        counts = np.zeros((64, 24), dtype=int)
        counts[:, :22] = 10
        counts[:, 22] = 10 * (f.xy[:, 0] >= 4)
        counts[:, 23] = 10 * ((f.xy[:, 0] + f.xy[:, 1]) % 2)
        with patch.object(nr, "WIDE", 23):
            chosen = nr.wide_panel([replace(f, counts=csr_matrix(counts), y=None)])
        np.testing.assert_array_equal(chosen, np.arange(23))

    def test_held_out_sign_change_only_flips_score_in_its_fold(self):
        fields = synthetic()
        flip = fields[:-1] + [replace(fields[-1], y=-fields[-1].y)]
        names = pd.DataFrame([["id" + str(i), "name" + str(i)] for i in range(40)])
        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch.object(nr, "PENALTIES", (0.005, 0.02)),
            patch.object(nr.baseline, "PENALTIES", (0.005,)),
            patch.object(nr, "WIDE", 26),
            patch.object(nr, "ARMS", ("rna22", "rna128")),
            patch.object(nr, "ANCHORS", 12),
        ):
            rows, grid, g = nr.run(fields, names)
            altered, grid2, g2 = nr.run(flip, names)
        pd.testing.assert_frame_equal(
            grid.query("held_out=='D'"), grid2.query("held_out=='D'")
        )
        pd.testing.assert_frame_equal(
            g.query("held_out=='D'"), g2.query("held_out=='D'")
        )
        for metric in ["rho", "within_tile"]:
            np.testing.assert_allclose(
                rows.query("held_out=='D'")[metric],
                -altered.query("held_out=='D'")[metric],
                atol=1e-12,
            )

    def test_summary_balances_donors_before_taking_marker_median(self):
        data = pd.DataFrame(
            [
                ("x", "y", d, t, v, v)
                for d, values in (
                    ("A", [0.1, 0.5, 0.9]),
                    ("A", [0.1, 0.5, 0.9]),
                    ("B", [0.8, 0.0, 0.8]),
                )
                for t, v in enumerate(values)
            ],
            columns=["inputs", "rule", "held_out", "target", "rho", "within_tile"],
        )
        tables = nr.summarize(data)
        self.assertAlmostEqual(tables["summary"].loc[("x", "y"), "rho"], 0.45)


if __name__ == "__main__":
    unittest.main()
