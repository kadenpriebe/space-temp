"""Synthetic trees, ancestral sampling, source-only fitting and forecast checks."""

import unittest
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from space_temp import night_lineage as l


def tree(seed=123):
    rng = np.random.default_rng(seed)
    n = 10
    frames = 152
    frame = np.repeat(np.arange(1, frames + 1), n)
    ids = np.tile(np.arange(n) + 1, frames)
    cells = tuple(rng.uniform(0.2, 2, (n, len(l.t.FEATURES))) for _ in range(frames))
    # Node zero in frame 91 divides into two local IDs in frame 92.
    # The cell with ID three bridges a missed detection around frame 110.
    edges = [(a, a + n) for a in range((frames - 1) * n) if a not in (901, 1082, 1092)]
    edges.extend([(900, 911), (1082, 1102)])
    return l.t.Graph(
        l.t.TEST, 1, 1, "condition", frames, cells, frame, ids, np.array(edges)
    )


class LineageTests(unittest.TestCase):
    def test_division_shares_ancestry_and_gap_stays_empty(self):
        g = tree()
        w = l.t.window(g)
        hist, root, split = l.ancestors(g, w)
        self.assertEqual(root[0], root[1])
        self.assertEqual(hist[0, 61], hist[1, 61])
        self.assertNotEqual(hist[0, 60], hist[1, 60])
        self.assertEqual(split[:, 61].sum(), 2)
        self.assertEqual(hist[2, 42], -1)
        self.assertEqual(hist[2, 43], 1082)
        self.assertEqual(hist[2, 41], 1102)

    def test_multiple_parents_are_rejected(self):
        g = tree()
        with self.assertRaises(ValueError):
            l.ancestors(
                replace(g, edges=np.vstack([g.edges, [901, 911]])), l.t.window(g)
            )

    def test_coverage_and_sparse_times_have_separate_checks(self):
        ok = np.ones((6, 145), bool)
        ok[1, 144] = False
        ok[2, 36] = False
        ok[3, 15:23] = False
        ok[4, 15:22] = False
        ok[5, 15:22] = ok[5, 48:55] = ok[5, 99] = False
        self.assertEqual(
            l.eligible(ok).tolist(), [True, False, False, False, True, False]
        )

    def test_spatial_summary_uses_other_finite_nuclei_and_density_ignores_signal(self):
        space = np.zeros((4, 4))
        space[:, 2] = np.arange(4)
        space[:, 0] = [100.0, 2.0, np.nan, 4.0]
        d, m, sd = l.neighborhood(space, [0, 3])
        np.testing.assert_allclose(d, [2.0, 2.0])
        np.testing.assert_allclose(m, [3.0, 51.0])
        np.testing.assert_allclose(sd, [1.0, 49.0])

    def test_aged_signal_does_not_enter_reference_or_change_the_founders(self):
        g = tree()
        meta, obs = l.summarize(g, l.t.window(g))
        for mat in g.all_cells[:-13]:
            mat[-1, 0] = 100.0
        changed, x = l.summarize(g, l.t.window(g))
        pd.testing.assert_frame_equal(meta, changed)
        pd.testing.assert_frame_equal(obs[l.RECENT], x[l.RECENT])
        self.assertFalse(obs.earlier.equals(x.earlier))
        owners = meta.set_index("cell").founder
        self.assertTrue((meta.founder != meta.donor.map(owners)).all())
        self.assertEqual(meta.representative.sum(), 9)
        self.assertEqual(len(set(meta.donor)), len(meta))

    def test_spearman_and_constant_policy(self):
        y = np.column_stack([np.arange(10), np.arange(10)[::-1], np.arange(10) % 3])
        x = np.random.default_rng(124).normal(size=(10, 3))
        expected = [spearmanr(a, b).statistic for a, b in zip(y.T, x.T, strict=True)]
        both = l.correlations(y, np.stack([x, np.ones_like(x)], axis=1))
        np.testing.assert_allclose(both[0], expected)
        np.testing.assert_allclose(both[1], 0)
        with self.assertRaises(ValueError):
            l.correlations(y[:4], x[:4])

    def test_linear_kernel_matches_direct_weighted_primal(self):
        rng = np.random.default_rng(14)
        x, y, test = rng.random((27, 5)), rng.random((27, 3)), rng.random((8, 5))
        groups = np.repeat([1, 2, 3], [7, 10, 10])
        w = 1 / (3 * np.array([7, 10, 10])[groups - 1])
        p = l.grid(x, y, groups, test)
        a, b = (x - w @ x) * np.sqrt(12 / 5), (test - w @ x) * np.sqrt(12 / 5)
        for j, penalty in enumerate(l.PENALTIES):
            beta = np.linalg.solve(
                a.T @ (w[:, None] * a) + np.eye(5) * penalty,
                a.T @ (w[:, None] * (y - w @ y)),
            )
            np.testing.assert_allclose(p[:, j], b @ beta + w @ y, atol=1.0e-9)

    def test_only_source_outcomes_used_and_all_views_locked(self):
        g = tree()
        w = l.t.window(g)
        rows, x = l.summarize(g, w)
        query = l.Cohort((w,), rows, x)
        train = l.Cohort(
            (),
            pd.concat(
                [rows.assign(date=l.t.TRAIN, movie=f"train{i}") for i in range(4)],
                ignore_index=True,
            ),
            pd.concat([x] * 4, ignore_index=True),
        )
        known = pd.DataFrame(
            np.random.default_rng(55).normal(size=(40, 3)), columns=l.t.MARKERS
        ).assign(status="ok")
        pred, selected = l.fit(train, known, query)
        self.assertEqual(set(pred), set(l.METHODS))
        self.assertTrue(selected.groupby("method").selected.sum().eq(1).all())
        self.assertTrue(selected.groupby("method").size().eq(14).all())
        before = l.fingerprint(query, pred)
        for name in l.METHODS:
            altered = pred.copy()
            altered[name] = altered[name] + 0.1
            self.assertFalse(before.equals(l.fingerprint(query, altered)))
        with self.assertRaises(ValueError):
            l.fit(train, known, train)


if __name__ == "__main__":
    unittest.main()
