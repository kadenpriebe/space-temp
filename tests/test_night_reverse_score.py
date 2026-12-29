import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_reverse_score as r


def grid():
    return pd.DataFrame(
        [
            {
                "movie": i,
                "method": method,
                "rank_score": 0.2 if method in r.rev.BASE else 0.25,
                "hits": 1 if method in r.rev.BASE else 2,
                "lost": 0,
            }
            for i in range(4)
            for method in [*r.rev.BASE, r.rev.EVEN]
        ]
    )


class ReverseScoreTests(unittest.TestCase):
    def test_field_lost_means_choice_failure_only(self):
        f = grid()
        f.loc[(f.method == r.rev.EVEN) & (f.movie == 0), "hits"] = 0
        row = r.compare(f, 4).set_index("method").loc[r.rev.EVEN]
        self.assertEqual(row.min_hit_gain, 2)
        self.assertFalse(row.choice_pass)
        self.assertTrue(row.rank_pass)

    def test_strict_majority_needed_even_if_average_clears(self):
        f = grid()
        f.loc[(f.method == "current") & (f.movie <= 1), "rank_score"] = 0.25
        f.loc[(f.method == "current") & (f.movie > 1), "rank_score"] = 0.01
        row = r.compare(f, 4).set_index("method").loc[r.rev.EVEN]
        self.assertGreater(row.min_rank_gain, 0.03)
        self.assertFalse(row.rank_pass)
        self.assertTrue(row.choice_pass)

    def test_invalid_ranks_cannot_be_dropped(self):
        f = grid()
        f.loc[0, "rank_score"] = np.nan
        row = r.compare(f, 4).set_index("method").loc[r.rev.EVEN]
        self.assertTrue(np.isnan(row.rank_score) or np.isnan(row.min_rank_gain))
        self.assertFalse(row.rank_pass)
        with self.assertRaises(ValueError):
            r.compare(f.iloc[1:], 4)

    def test_paired_schedule_directions(self):
        sample = []
        for mode in r.MODES:
            for date, method in zip(r.t.FIELDS, ["a", "b"], strict=True):
                f = grid()
                f["method"] = f.method.replace({r.rev.EVEN: method})
                f = pd.concat(
                    [
                        f,
                        f[f.method == "current"].assign(
                            method="b" if method == "a" else "a"
                        ),
                    ]
                )
                if date == r.t.TEST:
                    f = pd.concat(
                        [f, f[f.movie < 2].assign(movie=lambda x: x.movie + 4)]
                    )
                sample.append(f.assign(mode=mode, test=date))
        with patch.object(r.rev, "GRID", {"a": 1, "b": 2}):
            _, counts = r.summaries(pd.concat(sample))
        self.assertTrue((counts.loc[counts.test == "both", "joint"] == 0).all())
        self.assertTrue((counts.loc[counts.test != "both", "joint"] == 1).all())
