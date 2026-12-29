import unittest

import numpy as np
import pandas as pd

from space_temp.night_slot_random import distribution


class UniformSlots(unittest.TestCase):
    def test_sample_without_replacement(self):
        fields = pd.DataFrame(
            {
                "movie": ["a", "b"],
                "eligible": [4, 2],
                "available": [2, 1],
                "slots": [2, 1],
            }
        )
        result = distribution(fields)
        np.testing.assert_allclose(result.probability, [1 / 12, 5 / 12, 5 / 12, 1 / 12])
        self.assertAlmostEqual(result.at_least[2], 0.5)
        with self.assertRaises(ValueError):
            distribution(fields.assign(slots=5))

    def test_missing_outcomes_still_occupy_places(self):
        data = pd.DataFrame(
            {"movie": ["a"], "eligible": [6], "available": [2], "slots": [3]}
        )
        self.assertAlmostEqual(distribution(data).probability.iloc[0], 0.2)
