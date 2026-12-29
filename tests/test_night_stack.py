import io
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from space_temp import night_stack as blend


def field(name, donor, rng):
    xy = np.indices((18, 18)).reshape(2, -1).T + rng.normal(size=(324, 2)) * 0.01
    return blend.base.Field(
        name,
        donor,
        xy,
        rng.random((len(xy), len(blend.genes))),
        rng.random((len(xy), len(blend.panel))),
    )


def block(rng, n=94):
    q = np.linalg.qr(np.column_stack([np.ones(n), rng.normal(size=(n, n - 1))]))[0][
        :, 1:
    ]
    y = blend.ranks(rng.normal(size=(n, len(blend.panel))))
    x = blend.ranks(y[:, :, None] + rng.normal(size=(*y.shape, len(blend.EXPERTS))))
    return q, x, y


class Components(unittest.TestCase):
    def test_orthogonal_split_and_control(self):
        q, x, _ = block(np.random.default_rng(17))
        self.assertIs(blend.partition(q, x, None)[0], x)
        for seed in (None, 71):
            low, high = blend.partition(q, x, 32, seed)
            np.testing.assert_allclose(low + high, x, atol=1e-15)
            np.testing.assert_allclose((low * high).sum(axis=0), 0, atol=1e-13)
            selection = (
                np.arange(q.shape[1])
                if seed is None
                else np.random.default_rng(seed).permutation(q.shape[1])
            )
            expected = sum(
                a[:, None, None] * (a @ x.reshape(len(x), -1)).reshape(x.shape[1:])
                for a in q[:, selection[:2]].T
            )
            np.testing.assert_allclose(low, expected, atol=1e-14)
        with self.assertRaises(ValueError):
            blend.partition(q, x, 128)

    def test_nonnegative_anchor_exact_solution(self):
        # Orthogonal predictors separate into five scalar ridge regressions.
        y = np.array([-2.0, -1.0, 0.3, 1.5, 0.0])
        expected = np.mean(
            [
                np.maximum((y + p * blend.REFERENCE) / (1 + p), 0)
                for p in (0.003, 0.03, 0.3)
            ],
            axis=0,
        )
        np.testing.assert_allclose(blend.coefficient(np.eye(5), y), expected)
        np.testing.assert_allclose(
            blend.coefficient(np.zeros((5, 5)), y), blend.REFERENCE
        )

    def test_block_sizes_and_per_marker_unit_changes(self):
        rng = np.random.default_rng(24)
        _, x, y = block(rng)
        _, z, w = block(rng, 117)
        initial = blend.fit_component([(x, y), (z, w)])
        # Repeating rows in only one block cannot increase its influence.
        scale = np.logspace(-3, 3, len(blend.panel))
        changed = blend.fit_component(
            [
                (np.tile(x, (2, 1, 1)) * scale[:, None], np.tile(y, (2, 1)) * scale),
                (z, w),
            ]
        )
        np.testing.assert_allclose(initial, changed, atol=1e-11)
        with self.assertRaises(ValueError):
            blend.fit_component([(x, y * 0)])

    def test_combination_and_controls(self):
        rng = np.random.default_rng(29)
        blocks = [block(rng), block(rng, 87)]
        rules = blend.fit_rules(blocks)
        self.assertEqual(len(rules), 11)
        combined = rules["combined"][2]
        np.testing.assert_allclose(
            combined, (rules["shared"][2] + rules["individual"][2]) / 2
        )
        shared = rules["shared"][2]
        np.testing.assert_equal(shared, np.broadcast_to(shared[:, :1], shared.shape))
        for key, k in [("original_broad", 0), ("original_detail", 1)]:
            weights = rules[key][2]
            np.testing.assert_equal(
                weights[k], np.broadcast_to(blend.REFERENCE, weights[k].shape)
            )
            np.testing.assert_equal(weights[1 - k], combined[1 - k])
        self.assertEqual(rules["one_scale"][2].shape, (1, len(blend.panel), 5))
        for seed in (71, 173, 349):
            self.assertEqual(rules[f"shuffled_{seed}"][:2], (32, seed))

    def test_recombine_in_spot_coordinates(self):
        q, x, _ = block(np.random.default_rng(7))
        w = np.zeros((2, len(blend.panel), len(blend.EXPERTS)))
        w[0, :, 2] = 1
        w[1, :, 1] = 0.5
        result = blend.apply({"mix": (32, None, w)}, q, x)
        expected = (
            blend.partition(q, x[:, :, 2], 32)[0]
            + 0.5 * blend.partition(q, x[:, :, 1], 32)[1]
        )
        np.testing.assert_allclose(result["mix"], expected, atol=1e-14)
        for j, name in enumerate(blend.EXPERTS):
            np.testing.assert_equal(result[name], x[:, :, j])
        total = rankdata(x, axis=0).sum(axis=2)
        np.testing.assert_equal(
            rankdata(result["average"], axis=0), rankdata(total, axis=0)
        )


def fake_fit(train, queries, cache):
    assert not any(hasattr(q, "y") for q in queries)
    outputs = []
    for q in queries:
        assert all(f.name != q.name for f in train)
        for f in train:
            assert not np.intersect1d(q.xy[:, 0], f.xy[:, 0]).size
        shift = sum(f.y.mean() for f in train)
        outputs.append(
            np.stack(
                [
                    blend.ranks(
                        q.x[:, j : j + len(blend.panel)] + q.x[:, -1, None] * shift
                    )
                    for j in range(len(blend.EXPERTS))
                ],
                axis=2,
            )
        )
    return outputs


class Isolation(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(13)
        self.a = field("A1", "A+B", rng)
        self.b = field("B1", "A+B", rng)
        self.d = field("D1", "D", rng)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cache = Path(temp.name)

    def test_reject_labeled_or_overlapping_query(self):
        cases = [
            ([self.a], [self.b]),
            ([self.a], [blend.observed(self.a)]),
            ([self.a, self.d], [blend.observed(self.b)]),
        ]
        for train, queries in cases:
            with self.assertRaises(ValueError):
                blend.forecasts(train, queries, self.cache)
        with self.assertRaises(ValueError):
            blend.forecast([self.a, self.a, self.d], "D", self.cache)

    @patch.object(blend, "forecasts", side_effect=fake_fit)
    def test_validation_excludes_whole_images_or_quadrants(self, fit):
        with redirect_stdout(io.StringIO()):
            for source, count in [([self.a, self.b], 2), ([self.d], 4)]:
                fit.reset_mock()
                blocks, audit, rows = blend.cross_fit(source, self.cache)
                self.assertEqual(len(blocks), count)
                self.assertEqual(fit.call_count, count)
                self.assertEqual(len(audit), 5 * count)
                self.assertEqual(len(rows), 5 * count * len(blend.panel))
                for record in audit:
                    self.assertNotIn(
                        record["validation"], record["fit_blocks"].split("+")
                    )

    @patch.object(blend, "forecasts", side_effect=fake_fit)
    def test_protein_redaction_leaves_forecasts_and_weights_unchanged(self, fit):
        with redirect_stdout(io.StringIO()):
            first = blend.forecast([self.a, self.b, self.d], "D", self.cache)
            hidden = replace(self.d, y=None)
            second = blend.forecast([self.a, self.b, hidden], "D", self.cache)
        self.assertEqual(fit.call_count, 6)
        self.assertEqual(first[1:], second[1:])
        for key, values in first[0]["D1"].items():
            np.testing.assert_equal(values, second[0]["D1"][key])


class Scoring(unittest.TestCase):
    def test_gates_keep_local_and_overall_results_separate(self):
        summary = pd.DataFrame(
            0.70,
            columns=[
                "overall",
                "A+B",
                "D",
                "detail",
                "detail_A+B",
                "detail_D",
                "smooth",
            ],
            index=["original", "combined", "one_scale", "shuffled"],
        )
        summary.loc["combined"] = 0.722
        self.assertTrue(blend.decisions(summary).passed.all())
        summary.loc["combined", "detail_A+B"] = 0.7
        summary.loc["shuffled", "overall"] = 0.72
        self.assertEqual(
            list(blend.decisions(summary).passed), [True, True, False, False]
        )
        summary.loc["combined", "detail_A+B"] = 0.71
        summary.loc["combined", "smooth"] = 0.69
        summary.loc["combined", "D"] = 0.7
        self.assertFalse(blend.decisions(summary).passed.any())

    def test_reference_checks_fail_closed(self):
        table = pd.DataFrame.from_dict(blend.CHECKS, orient="index")
        blend.check(table)
        table.loc["regional", "overall"] = np.nan
        with self.assertRaises(ValueError):
            blend.check(table)

    def test_average_seeds_and_sections_before_donors(self):
        rows = []
        for method in ("original", "one_scale", "combined", "shuffled"):
            for held, section, value in [
                ("A+B", "A1", 0.1),
                ("A+B", "B1", 0.3),
                ("D", "D1", 0.6),
            ]:
                for marker in blend.panel:
                    for offset in (0, 0.3, 0.3) if method == "shuffled" else (0,):
                        rho = value + offset
                        rows.append(
                            {
                                "held": held,
                                "field": section,
                                "marker": marker,
                                "method": method,
                                "rho": rho,
                                "smooth": rho,
                                "detail": rho,
                                "random_detail": rho,
                                "within_tile": rho,
                                "smooth_term": rho,
                                "detail_term": 0.0,
                                "random_term": 0.0,
                            }
                        )
        with patch.object(blend, "check"):
            result = blend.summarize(rows)["summary"].set_index("method")
        self.assertAlmostEqual(result.loc["combined", "overall"], 0.4)
        self.assertAlmostEqual(result.loc["shuffled", "overall"], 0.6)
