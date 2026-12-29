import contextlib
import io
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from space_temp import night_breadth as breadth
from space_temp import night_panel as design
from space_temp.night_rna import Section
from space_temp.transfer import panel


def example():
    rng = np.random.default_rng(116)
    xy = np.indices((8, 8)).reshape(2, -1).T
    return [
        Section(
            name,
            name[0],
            xy,
            csr_matrix(rng.poisson(16, (64, 58))),
            rng.random((64, len(panel))),
        )
        for name in ["A1", "A2", "D1"]
    ]


class BreadthTests(unittest.TestCase):
    def test_prefixes_reproduce_both_existing_selections(self):
        train = example()[:2]
        with (
            patch.object(breadth, "WIDTHS", (8, 22, 36)),
            patch.object(design, "CONTROLS", 1),
        ):
            previous, _ = design.select(train, 101)
            new = breadth.gene_orders(train)
        for key in ("supervised", "spatial"):
            np.testing.assert_array_equal(new[key][:22], previous[key, 0])
            self.assertEqual(len(set(new[key])), 36)

    def test_budget_is_achievable_for_all_nested_panels(self):
        rng = np.random.default_rng(701)
        a, b = [rng.poisson(2, (42, 32)) for _ in range(2)]
        cap = breadth.count_cap([a, b])
        np.testing.assert_array_equal(
            cap, np.minimum(a[:, :8].sum(axis=1), b[:, :8].sum(axis=1))
        )
        for panel_values in (a, b):
            for width in (8, 16, 22, 32):
                self.assertTrue(np.all(panel_values[:, :width].sum(axis=1) >= cap))
        with self.assertRaises(ValueError):
            breadth.thin(a, cap + 500, 128, rng)

    def test_draws_match_target_and_keep_disjoint_half_counts(self):
        counts = np.full((20000, 8), 10, dtype=int)
        counts[:2] = 0
        cap = counts.sum(axis=1)
        pooled, a, b = breadth.thin(counts, cap, 32, np.random.default_rng(101))
        self.assertTrue(np.all(pooled <= counts))
        self.assertTrue(np.all(a >= 0))
        self.assertTrue(np.all(b >= 0))
        np.testing.assert_array_equal(a + b, pooled)
        self.assertAlmostEqual(pooled[2:].sum(axis=1).mean(), 32, delta=0.15)
        self.assertAlmostEqual(a[2:].sum(axis=1).mean(), 16, delta=0.15)

    def test_duplicate_table_adds_no_information(self):
        a = example()[0]
        counts = a.counts.toarray()[:, :22]
        pools = design.Map(a).pools
        np.testing.assert_array_equal(
            breadth.features(counts, pools), breadth.features(2 * counts, pools)
        )

    def test_no_test_outcome_changes_the_measured_inputs(self):
        fields = example()
        modified = fields[:2] + [replace(fields[2], y=-fields[2].y)]
        names = pd.DataFrame({"id": np.arange(58), "symbol": np.arange(58)})
        with (
            patch.object(breadth, "WIDTHS", (8, 22)),
            patch.object(breadth, "DRAWS", 1),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            first, genes = breadth.run(fields, names)
            changed, other = breadth.run(modified, names)
        pd.testing.assert_frame_equal(
            genes.query("held_out=='D'"), other.query("held_out=='D'")
        )
        base = first.query("held_out=='D'")
        altered = changed.query("held_out=='D'")
        pd.testing.assert_frame_equal(
            base.drop(columns=panel), altered.drop(columns=panel)
        )
        np.testing.assert_allclose(base[panel], -altered[panel], atol=1e-12)
        self.assertEqual(len(breadth.summarize(first)["summary"]), 24)

    def test_repeats_and_images_do_not_inflate_donor_weight(self):
        rows = []
        for donor, images, value in (("A", ("A1", "A2"), 0.15), ("D", ("D1",), 0.55)):
            for image in images:
                for draw in range(3):
                    rows.append(
                        [
                            "supervised",
                            22,
                            "128",
                            "matched",
                            donor,
                            image,
                            draw,
                            112,
                            110,
                            0.9,
                            *([value] * len(panel)),
                        ]
                    )
        df = pd.DataFrame(
            rows,
            columns=[
                *breadth.KEYS,
                "held_out",
                "image",
                "draw",
                "expected",
                "retained",
                "nonzero",
                *panel,
            ],
        )
        summary = breadth.summarize(df)
        self.assertAlmostEqual(summary["summary"].iloc[0]["median"], 0.35)
        self.assertEqual(len(summary["draws"]), 3)


if __name__ == "__main__":
    unittest.main()
