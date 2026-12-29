import unittest

import numpy as np

from space_temp.sweep_chip import GROUP, PANEL, evaluate, predict


class ChipTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        self.x = rng.uniform(size=(6, 4, 230))
        self.y = rng.uniform(size=(6, 230))

    def test_query_cannot_change_panel_or_references(self):
        x = self.x[1:]
        y = self.y[1:]
        first, p = predict(x, y, GROUP[1:], self.x[0], GROUP[0])
        other, q = predict(x, y, GROUP[1:], -self.x[0], GROUP[0])
        self.assertEqual(len(first), PANEL)
        np.testing.assert_array_equal(first, other)
        np.testing.assert_array_equal(p["peer"], q["peer"])
        np.testing.assert_allclose(p["peer"], self.y[1:3, first].mean(0))
        np.testing.assert_allclose(q["day4"], -p["day4"])

    def test_no_outer_labels_used_in_selection(self):
        frame = evaluate(self.x, self.y, GROUP)
        self.y[0] += 10
        alt = evaluate(self.x, self.y, GROUP)
        base = frame[frame.chip == 1]
        other = alt[alt.chip == 1]
        self.assertEqual(list(base.chosen), list(other.chosen))
        self.assertGreater(other.mae.min(), base.mae.max())
