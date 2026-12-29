import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_position as p


class IsolatedInputs(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(761)
        self.xy = rng.normal(size=(501, 2))
        self.x = rng.normal(size=(501, 22))
        self.y = rng.normal(size=(501, 8))
        self.ref = p.ranks(rng.normal(size=(501, 8)))
        self.pool, self.test = p.sampling.splits(self.xy, 7587, region=True)
        self.designs = p.distance.kernels(
            p.sampling.features(self.xy, self.x), self.pool, self.test
        )

    def test_coordinate_design_matches_previous_kernel(self):
        kernels, d2 = p.position_kernel(self.xy, self.pool, self.test)
        for observed, expected in zip(kernels, self.designs["position"], strict=True):
            np.testing.assert_array_equal(observed, expected)
        np.testing.assert_allclose(
            d2, ((self.xy[self.test, None] - self.xy[None, self.pool]) ** 2).sum(axis=2)
        )

    def test_coordinate_policy_never_needs_rna(self):
        def run(**kw):
            return p.trial(self.xy, self.pool, self.test, lambda i: self.y[i], **kw)

        with (
            patch.object(p.budget, "predict", side_effect=AssertionError),
            patch.object(p.sampling, "features", side_effect=AssertionError),
            patch.object(p.distance, "kernels", side_effect=AssertionError),
        ):
            only = run()
        self.assertEqual(len(only), 4)
        for study, kernel in [("sprox", "mixed"), ("lymph_node", "rna")]:
            full = run(study=study, design=self.designs[kernel], reference=self.ref)
            self.assertEqual(len(full), 17)
            for key, result in only.items():
                np.testing.assert_array_equal(result, full[key])

    def test_paths_are_fixed_and_every_predictor_sees_its_own_panel(self):
        calls = []
        forecasts = []
        observe = p.local

        def read(ids):
            if np.intersect1d(ids, self.test).size:
                self.assertEqual(len(forecasts), 8)
                np.testing.assert_array_equal(ids, self.test)
            else:
                self.assertEqual(plans.call_count, 2)
                self.assertEqual(len(set(ids)), 15)
                np.testing.assert_array_equal(ids[:5], self.pool[:5])
            calls.append(ids)
            return self.y[ids]

        def local(k, c, idx, y):
            np.testing.assert_array_equal(self.pool[idx], calls[-1])
            np.testing.assert_array_equal(y, self.y[calls[-1]])
            forecasts.append(idx)
            return observe(k, c, idx, y)

        with (
            patch.object(p, "local", side_effect=local),
            patch.object(p, "choose", wraps=p.choose) as plans,
        ):
            scores = p.trial(
                self.xy,
                self.pool,
                self.test,
                read,
                study="sprox",
                design=self.designs["mixed"],
                reference=self.ref,
            )
        self.assertEqual(len(calls), 5)
        np.testing.assert_allclose(
            scores["none", "none", "reference"],
            p.sampling.rho(self.y[self.test], self.ref[self.test]),
        )

    def test_direct_ridge_and_inverse_distance(self):
        (k, c), d2 = p.position_kernel(self.xy, self.pool, self.test)
        ids = p.choose(k, c)["targeted"]
        y = self.y[self.pool[ids]]
        coef = np.linalg.solve(k[np.ix_(ids, ids)] + 0.25 * np.eye(15), p.ranks(y))
        np.testing.assert_allclose(p.local(k, c, ids, y), c[:, ids] @ coef, atol=1e-12)
        pred = np.array(
            [np.average(p.ranks(y), weights=1 / d[ids], axis=0) for d in d2]
        )
        np.testing.assert_allclose(p.inverse(d2, ids, y), pred, atol=1e-12)
        with self.assertRaises(ValueError):
            p.local(k, c, ids, y[1:])

    def test_reject_overlap_and_incomplete_reference_before_purchase(self):
        def reader(_):
            self.fail("Early read")

        with self.assertRaises(ValueError):
            p.trial(self.xy, self.pool, self.test, reader, study="sprox")
        with self.assertRaises(ValueError):
            p.trial(self.xy, self.pool, self.pool[:5], reader)


class Scoring(unittest.TestCase):
    def frame(self):
        rows = []
        for study in p.distance.PRIMARY:
            for donor in ("A", "B"):
                for j in range(2):
                    rows.append((study, donor, j, "none", "none", "reference", 0.4))
                    for selection in ["position", "study"]:
                        for policy in ["general", "targeted"]:
                            for method, base in zip(
                                ["position", "inverse", "measured", "full"],
                                [0.30, 0.29, 0.33, 0.45],
                                strict=True,
                            ):
                                score = (
                                    base
                                    + 0.01 * (policy == "targeted")
                                    + 0.02 * (selection == "study")
                                )
                                rows.append(
                                    (study, donor, j, selection, policy, method, score)
                                )
        return pd.DataFrame(rows, columns=["study", "donor", "repeat", *p.KEYS, "rho"])

    def test_effects_add_up_and_controls_do_not_decide(self):
        frame = self.frame()
        decisions = p.comparisons(frame)["decisions"]
        self.assertEqual(len(decisions), 6)
        self.assertTrue(decisions.passed.all())
        gains = p.paired(frame)
        np.testing.assert_allclose(gains.placement, 0.01)
        np.testing.assert_allclose(gains.rna_at_same_sites, 0.15)
        np.testing.assert_allclose(
            gains.total_change, gains.rna_at_same_sites + gains.selection_change
        )
        np.testing.assert_allclose(
            gains.kernel_change + gains.full_over_measured, gains.rna_at_same_sites
        )
        frame.loc[frame.predictor == "inverse", "rho"] = 0.95
        pd.testing.assert_frame_equal(decisions, p.comparisons(frame)["decisions"])

    def test_one_negative_donor_fails_even_with_positive_average(self):
        frame = self.frame()
        frame.loc[
            (frame.donor == "A")
            & (frame.selection == "position")
            & (frame.predictor == "full"),
            "rho",
        ] = 0.30
        rows = p.comparisons(frame)["decisions"]
        outcome = rows[rows.contrast == "rna_at_same_sites"]
        self.assertTrue((outcome.gain > 0.01).all())
        self.assertFalse(outcome.passed.any())
        self.assertTrue(rows[rows.contrast == "placement"].passed.all())

    def test_partial_cross_or_invalid_scores_are_rejected(self):
        frame = self.frame()
        with self.assertRaises(ValueError):
            p.paired(frame.iloc[1:])
        with self.assertRaises(ValueError):
            p.comparisons(frame[frame.donor == "A"])
        frame.loc[1, "rho"] = np.nan
        with self.assertRaises(ValueError):
            p.paired(frame)

    def test_archive_verifies_all_four_plans_within_section(self):
        raw = []
        old = []
        for i, study in enumerate(["sprox"] * 3 + ["tonsil"] * 2 + ["lymph_node"] * 2):
            for policy in ("general", "targeted"):
                for selection in ("position", "study"):
                    kernel = (
                        "position"
                        if selection == "position"
                        else p.distance.PRIMARY[study]
                    )
                    meta = (study, str(i), str(i), policy)
                    old.append((*meta, kernel, "chosen", 0.5))
                    for j in range(2):
                        raw.append((*meta, selection, j, 0.4 + 0.2 * j))
        cols = ["study", "section", "donor", "policy"]
        a = pd.DataFrame(raw, columns=cols + ["selection", "repeat", "rho"])
        b = pd.DataFrame(old, columns=cols + ["kernel", "control", "rho"])
        with patch.object(p.distance, "NEW", (56, 2)):
            self.assertEqual(len(p.archived_scores(a, b)), 28)
            b.loc[0, "rho"] += 1e-5
            with self.assertRaises(ValueError):
                p.archived_scores(a, b)


class ProteinArchive(unittest.TestCase):
    def test_repeated_check_avoids_reference_and_catches_changed_scores(self):
        xy = np.random.default_rng(81).normal(size=(500, 2))
        y = np.random.default_rng(47).normal(size=(500, 7))
        pool, test = p.sampling.splits(xy, p.NEW[0], region=True)
        scores = p.trial(xy, pool, test, lambda i: y[i])
        names = [str(i) for i in range(7)]
        rows = [
            (name, *key, float(value.mean()))
            for name in names
            for key, value in scores.items()
        ]
        section = pd.DataFrame(rows, columns=["section", *p.KEYS, "rho"])
        images = [(n, xy, lambda idx: y[idx]) for n in names]
        with (
            patch.object(p, "NEW", (p.NEW[0], 1)),
            patch.object(p, "protein_sections", return_value=images),
            patch.object(p.distance, "studies", side_effect=AssertionError),
            patch.object(p.night_paired, "load_rna", side_effect=AssertionError),
        ):
            self.assertEqual(p.verify_positions(None, None, section), 28)
            section.loc[0, "rho"] -= 1e-6
            with self.assertRaises(ValueError):
                p.verify_positions(None, None, section)
            with self.assertRaises(ValueError):
                p.verify_positions(None, None, section.iloc[1:])
