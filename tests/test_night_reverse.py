import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_reverse as r


def rows(date):
    return pd.DataFrame(
        [
            {
                "date": date,
                "movie": f"{date}_F{k}",
                "well": k,
                "cell": j,
                "root": j // 2,
            }
            for k in range(r.t.FIELDS[date])
            for j in range(12)
        ]
    )


class TransferTests(unittest.TestCase):
    def test_every_grid_choice_once(self):
        self.assertEqual(len({tuple(v) for v in r.GRID.values()}), 495)
        np.testing.assert_array_equal(r.GRID[r.EVEN], [0, 36, 72, 108])
        self.assertNotIn(tuple(r.burst.BURST), {tuple(v) for v in r.GRID.values()})
        self.assertTrue(all(t[-1] < 144 for t in r.GRID.values()))

    def test_no_mixed_dates(self):
        a, b = r.t.TEST, r.t.TRAIN
        source = rows(a)
        bad = source.copy()
        bad.loc[0, "date"] = b
        for sample, ends, target in [
            (bad, source, b),
            (source, rows(b), b),
            (source, source, a),
        ]:
            with self.assertRaises(ValueError):
                r.training(sample, ends, a, target)

    def test_reverse_training_ranks_survivors_within_field(self):
        meta = rows(r.t.TEST)

        def observed(meta, unused):
            return meta.assign(
                matches=meta.cell.gt(0).astype(int),
                **{name: meta.cell for name in r.t.MARKERS},
            )

        with (
            patch.object(r.h, "descendants", return_value=None),
            patch.object(r.h, "attach", side_effect=observed),
        ):
            labels = r.training(meta, meta, r.t.TEST, r.t.TRAIN)
        self.assertEqual(len(labels.index), 66)
        np.testing.assert_allclose(labels.truth[:11, 1], np.arange(1, 12) / 11)

    def test_chunking_preserves_family_priority(self):
        meta = rows(r.t.TRAIN)
        array = np.repeat(meta.cell.to_numpy()[:, None], 3, axis=1)
        d = {f"m{i}": array for i in range(26)}
        f, digests = r.order(meta, d, r.t.TRAIN)
        self.assertEqual(len(digests), 4 * 26)
        self.assertTrue(f.pick_m0.equals(f.pick_m25))
        self.assertTrue(f.loc[f.root == 5, "pick_m25"].eq(1).all())
        with self.assertRaises(ValueError):
            r.order(meta, d, r.t.TEST)
