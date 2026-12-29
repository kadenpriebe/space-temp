"""Checks of the ion controls with small, synthetic fields."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from space_temp import night_ions as ni
from space_temp import sweep_links as sl
from space_temp.transfer import ranks


class IonControlTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(241)
        self.xy = np.indices((7, 7)).reshape(2, -1).T
        self.x = self.rng.uniform(size=(49, 4))
        self.y = self.rng.normal(size=(49, 5))

    def test_image_basis_and_projection(self):
        features = ni.features(self.xy, self.x)
        np.testing.assert_allclose(
            features["original"], sl.features(self.xy, self.x)["coord/only"]
        )
        for key in ni.POSITIONS:
            for block in ni.residuals(features, key).values():
                np.testing.assert_allclose(block.mean(axis=0), 0, atol=1e-11)
                np.testing.assert_allclose(features[key].T @ block, 0, atol=1e-11)

    def test_reorientations_preserve_distances_and_radial_features(self):
        others = list(ni.orientations(self.xy))
        self.assertEqual(len({o.tobytes() for o in others + [self.xy]}), 8)
        for other in others:
            np.testing.assert_allclose(
                ni.position(self.xy)["radial"], ni.position(other)["radial"]
            )
            np.testing.assert_allclose(
                np.linalg.norm(other - other[:1], axis=1),
                np.linalg.norm(self.xy - self.xy[:1], axis=1),
            )

    def test_shuffle_stays_inside_tiles(self):
        order = ni.tile_order(self.xy, self.rng)
        np.testing.assert_array_equal(np.sort(order), np.arange(len(order)))
        np.testing.assert_array_equal(self.xy[order] // 2, self.xy // 2)
        self.assertTrue(np.any(self.xy[order] != self.xy))

    def test_wrong_channel_score_matches_explicit_correlation_grid(self):
        p = self.rng.normal(size=self.y.shape)
        truth = ranks(self.y)
        for basis in (None, ni.position(self.xy)["degree3"]):
            original, wrong = ni.identity_check(p, truth, basis)
            matrix = np.stack(
                [
                    sl.spearman(np.roll(p, j, axis=1), truth, basis)
                    for j in range(p.shape[1])
                ]
            )
            np.testing.assert_allclose(original, matrix[0], atol=1e-12)
            np.testing.assert_allclose(wrong, matrix[1:].mean(axis=0), atol=1e-12)

    def test_opposing_channels_can_follow_one_gradient(self):
        t = self.x[:, :1] * np.array([1.0, -1.0, -1.0, 1.0])
        axes, frac = ni.spatial_components([t, -2 * t])
        self.assertAlmostEqual(frac[0], 1.0)
        np.testing.assert_allclose((t @ axes[:1].T) @ axes[:1], t, atol=1e-12)
        matched, wrong = ni.identity_check(t, ranks(t))
        np.testing.assert_allclose(matched, 1.0)
        np.testing.assert_allclose(wrong, -1 / 3)

    def test_held_out_outcomes_only_change_the_scores(self):
        fields = [
            sl.Field(
                name,
                name[0],
                self.xy,
                self.x + self.rng.uniform(size=self.x.shape),
                self.y + self.rng.normal(size=self.y.shape),
            )
            for name in ("A1", "A2", "E1", "E2")
        ]
        flipped = [replace(f, y=-f.y) if f.donor == "E" else f for f in fields]
        cols = list("abcde")
        with patch.object(sl, "PENALTIES", (0.005,)), patch.object(ni, "SHUFFLES", 2):
            summary1, _, _, settings1 = ni.run(fields, cols)
            summary2, _, _, settings2 = ni.run(flipped, cols)
        self.assertEqual(settings1.loc["E"].to_dict(), settings2.loc["E"].to_dict())
        np.testing.assert_allclose(summary1["E"], -summary2["E"], atol=1e-12)

    def test_no_gain_falls_back_to_the_coordinate_forecast(self):
        fields = [sl.Field(k, "A", self.xy, self.x, self.y) for k in ("A1", "A2")]
        [pred], _ = ni.forecast(fields, [(self.xy, self.x)])
        with patch.object(ni, "SHUFFLES", 2):
            out = ni.diagnostics(self.xy, ranks(self.y), pred, False, self.rng)
        np.testing.assert_allclose(out["position"], out["primary"])


if __name__ == "__main__":
    unittest.main()
