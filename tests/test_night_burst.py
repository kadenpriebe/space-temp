import unittest

import numpy as np
import pandas as pd

from space_temp import night_burst as b


class BurstTests(unittest.TestCase):
    def test_spacing(self):
        np.testing.assert_array_equal(b.SPACED, [12, 84, 96, 120])
        np.testing.assert_array_equal(144 - b.BURST, [4, 3, 2, 1])
        self.assertEqual(len(b.PRIOR), 35)

    def test_no_dependence_on_unscheduled_readings(self):
        rng = np.random.default_rng(3)
        x = pd.DataFrame(rng.normal(size=(15, len(b.h.CURRENT))), columns=b.h.CURRENT)
        panel = b.v.Panel(
            b.h.View(pd.DataFrame({"movie": ["a"] * 7 + ["b"] * 8}), x),
            rng.normal(size=(15, 144)),
        )
        for ticks in (b.BURST, b.SPACED):
            b.preserved(panel, ticks)
            self.assertEqual(
                b.v.sparse(panel, ticks, True).shape[1], len(b.h.CURRENT) + 4
            )

    def test_changed_prior_lists_are_rejected(self):
        data = pd.DataFrame(
            [
                {"movie": n, "method": m, "sha256": "initial"}
                for n in range(6)
                for m in ["selected5", "current"]
            ]
        )
        b.check("slots", data, data)
        with self.assertRaises(ValueError):
            b.check("slots", data.assign(sha256="changed"), data)
