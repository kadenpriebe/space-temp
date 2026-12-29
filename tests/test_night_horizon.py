"""Synthetic movies check time gates, ancestry, endpoint ranks and comparison rules."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_horizon as h


def movie():
    n, frames = 10, 45
    rng = np.random.default_rng(39)
    cells = tuple(rng.uniform(0.1, 2, (n, len(h.t.FEATURES))) for _ in range(frames))
    # Cell 1 divides at frame 10. Cell 3 misses frame 16.
    # Cell 4 has two daughters after the 6 h cutoff (41), one via a skipped frame.
    edges = [
        (k, k + n) for k in range(n * (frames - 1)) if k not in (91, 142, 152, 414)
    ]
    edges += [(90, 101), (142, 162), (403, 424)]
    return h.t.Graph(
        h.t.TEST,
        1,
        1,
        "condition",
        frames,
        cells,
        np.repeat(np.arange(1, frames + 1), n),
        np.tile(np.arange(1, n + 1), frames),
        np.asarray(edges),
    )


def view(g):
    prefix = h.truncate(g, h.cutoff(6))
    return h.summarize(prefix, [h.context(x) for x in prefix.all_cells])


def outcomes(g):
    fixed = np.tile(np.arange(1.0, 11.0)[:, None], (1, 3))
    fixed[4], fixed[5] = 6, 5
    fixed[8, 2] = np.nan
    matched = {k: [k - 1] for k in range(1, 11) if k != 7}
    matched[8] = [6, 7]
    with patch.object(h, "HOURS", (6,)):
        return h.terminal_graph(g, (matched, {}, fixed))


class HorizonTests(unittest.TestCase):
    def test_observed_ancestry_follows_daughters_but_never_fills_gaps(self):
        graph = h.truncate(movie(), h.cutoff(6))
        a = h.ancestry(graph)
        self.assertEqual(a.shape, (10, 37))
        self.assertEqual(a[0, 5], a[1, 5])
        self.assertNotEqual(a[0, 6], a[1, 6])
        self.assertEqual(a[2, 11], -1)
        self.assertEqual(a[2, 12], 162)
        with self.assertRaises(ValueError):
            h.ancestry(replace(graph, edges=np.vstack([graph.edges, [91, 101]])))

    def test_post_cutoff_birth_and_measurement_cannot_change_inputs(self):
        g = movie()
        first = view(g)
        for block in g.all_cells[41:]:
            block[:] = np.nan
        altered = view(replace(g, edges=g.edges[:-1]))
        pd.testing.assert_frame_equal(first.meta, altered.meta)
        pd.testing.assert_frame_equal(first.x, altered.x)
        self.assertEqual(first.meta.root.iloc[0], first.meta.root.iloc[1])
        self.assertTrue(
            (first.meta.root != first.meta.root.to_numpy()[first.meta.donor]).all()
        )
        self.assertEqual(first.meta.donor.nunique(), len(first.meta))

    def test_only_molecular_history_changes_with_earlier_signal(self):
        g = movie()
        original = view(g)
        for block in g.all_cells[4:40]:
            block[7, 0] = 500
        changed = view(g)
        pd.testing.assert_frame_equal(original.x[h.CURRENT], changed.x[h.CURRENT])
        for col in ["mean", "time0", "visit1", "near2"]:
            self.assertFalse(original.x[col].equals(changed.x[col]), col)

    def test_availability_checks_global_quarter_and_sparse_visits(self):
        good = np.ones((6, 37), bool)
        good[1, 18] = False
        good[2, -1] = False
        good[3, 1:6] = False
        good[4, 1:5] = good[4, 11:15] = False
        good[5, 1:5] = good[5, 11:14] = False
        self.assertEqual(
            h.eligible(good).tolist(), [True, False, False, False, False, True]
        )
        with self.assertRaises(ValueError):
            h.eligible(good[:, :-1])

    def test_neighbors_exclude_self_and_missing_signal(self):
        cells = np.zeros((4, 4))
        cells[:, 0] = [1, 3, 5, np.nan]
        cells[:, 2] = np.arange(4)
        stats = h.context(cells)
        np.testing.assert_allclose(stats[0], [2, 4, 1])
        np.testing.assert_allclose(stats[3, :2], [2, 3])
        cells[2, 0] = np.nan
        np.testing.assert_allclose(h.context(cells)[0], [2, 3, 0])

    def test_each_terminal_maps_once_and_equal_means_stay_tied(self):
        g = movie()
        terminal = outcomes(g)
        self.assertEqual(terminal.registered.sum(), 7)
        table = h.attach(view(g).meta, h.descendants(terminal, 6)).set_index("cell")
        self.assertEqual(table.matches.sum(), 7)
        self.assertEqual(table.loc[4, "matches"], 2)
        self.assertEqual(table.loc[4, "NANOG"], 5 / 7)
        self.assertEqual(table.loc[4, "ISL1"], table.loc[6, "ISL1"])
        self.assertEqual(table.loc[5, "terminal"], 0)
        self.assertEqual(table.loc[7, "terminal"], 1)
        self.assertTrue(table.loc[[5, 7, 8, 9], "SOX2"].isna().all())
        strict = h.descendants(terminal, 6, strict=True).set_index("cell")
        self.assertEqual(strict.loc[4, "ISL1"], 4 / 7)
        self.assertEqual(strict.matches.sum(), 6)
        # A missing observation earlier in the movie should not affect strict follow-up.
        self.assertEqual(strict.loc[3, "matches"], 1)

    def test_fixed_families_use_every_eligible_prediction_even_if_unscored(self):
        g = movie()
        seed = view(g)
        terminal = outcomes(g)
        later = h.View(seed.meta[seed.meta.root != 10], seed.x)
        stable = h.fixed_families({6: seed, 12: later}, terminal)[g.movie]
        self.assertEqual(stable.index.tolist(), [1, 3, 4, 6])
        self.assertEqual(stable.loc[1, "ISL1"], 1.5 / 7)
        given = h.attach(seed.meta, h.descendants(terminal, 6))
        given.loc[1, "matches"] = 0
        pred = np.tile(np.arange(10)[:, None, None], (1, 2, 3))
        _, fixed = h.observations("fixed_families", seed.meta, given, pred, stable)
        _, family = h.observations("families", seed.meta, given, pred, stable)
        self.assertEqual(fixed[0, 0, 0], 1.5)
        self.assertEqual(family[0, 0, 0], 1)

    def test_training_date_and_one_choice_per_arm(self):
        g = movie()
        v = view(g)
        labels = outcomes(g)
        with self.assertRaises(ValueError):
            h.training({6: v}, labels)
        source = h.View(
            pd.concat(
                [v.meta.assign(date=h.t.TRAIN, movie=f"source{i}") for i in range(4)],
                ignore_index=True,
            ),
            pd.concat([v.x] * 4, ignore_index=True),
        )
        train = pd.concat(
            [labels.assign(movie=f"source{i}") for i in range(4)], ignore_index=True
        )
        records = h.training({6: source}, train)
        choices, selection = h.select(records)
        self.assertEqual(set(choices), set(h.ARMS))
        self.assertTrue(selection.groupby("method").selected.sum().eq(1).all())
        self.assertTrue(selection.groupby("method").size().eq(14).all())
        pooled = h.shared_choice(selection.sample(frac=1, random_state=5))
        avg = selection.groupby(["kernel", "penalty"]).train_validation_rho.mean()
        self.assertEqual(h.model.GRID[pooled], avg.idxmax())
        with self.assertRaises(ValueError):
            h.shared_choice(selection.iloc[:-1])
        estimates = h.forecast(records, choices, {6: v})[6]
        self.assertEqual(estimates.shape, (10, len(h.METHODS), 3))
        self.assertTrue(np.isfinite(estimates).all())
        with self.assertRaises(ValueError):
            h.forecast(records, choices, {6: source})

    def test_missing_fields_cannot_be_silently_skipped(self):
        fields = pd.DataFrame(
            [
                {
                    "hour": 6,
                    "mode": "current_cells",
                    "well": j // 3 + 1,
                    "movie": j,
                    "marker": marker,
                    **dict.fromkeys(h.METHODS, 0.1),
                    "ordered": 0.31,
                    "spatial": 0.35,
                }
                for j in range(6)
                for marker in h.t.MARKERS
            ]
        )
        summary = h.curves(fields)
        self.assertEqual(h.decision(summary)["status"], "crossing")
        self.assertTrue(h.decision(summary)["spatial"])
        ages = pd.concat([summary.assign(hour=h) for h in (6, 12)])
        self.assertEqual(h.thresholds(ages).consecutive_start.tolist(), [True, False])
        summary.loc[summary.scope == "well1", "tracking"] = 0.4
        self.assertEqual(h.decision(summary)["status"], "below")
        summary = h.curves(fields)
        summary.loc[summary.scope.isin(["ISL1", "NANOG"]), "current"] = 0.4
        self.assertEqual(h.decision(summary)["status"], "below")
        fields.loc[0, "ordered"] = np.nan
        self.assertEqual(h.decision(h.curves(fields))["status"], "inconclusive")
        with self.assertRaises(ValueError):
            h.curves(fields.iloc[:-1])


if __name__ == "__main__":
    unittest.main()
