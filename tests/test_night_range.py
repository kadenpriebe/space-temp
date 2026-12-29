"""Check the expanded graph search and reuse of prior source scores."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from space_temp import night_range as r


def synthetic():
    rows = []
    for i, spec in enumerate(r.CONFIGS):
        for step in r.CHECKS:
            rows.append(
                [
                    "test",
                    i,
                    *spec,
                    step,
                    step / 2000 + int(spec[2] == "extended") * 0.2,
                    *np.zeros(8),
                ]
            )
    return pd.DataFrame(rows, columns=r.COLUMNS)


class TestRange(unittest.TestCase):
    def test_separate_axes(self):
        chosen = r.choose(synthetic())
        self.assertTrue(chosen.groupby("method").config.nunique().eq(5).all())
        self.assertEqual(set(chosen[chosen.method == "restricted"].step), {220})
        self.assertEqual(set(chosen[chosen.method == "restricted"]["range"]), {"long"})
        self.assertEqual(set(chosen[chosen.method == "more_steps"].step), {1100})
        self.assertEqual(set(chosen[chosen.method == "more_steps"]["range"]), {"long"})
        self.assertEqual(set(chosen[chosen.method == "farther"].step), {220})
        self.assertEqual(set(chosen[chosen.method == "graph"]["range"]), {"extended"})
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            r.choose(synthetic().iloc[:-1])

    def test_unique_fits(self):
        choices = r.choose(synthetic())
        work = r.work(choices)
        self.assertEqual(len(work), 10)
        self.assertTrue(all(steps == [220, 1100] for _, _, steps in work))

    def test_resume_requires_whole_matching_source_configurations(self):
        batch = synthetic().query("config < 2")
        jobs = [("test", i) for i in range(4)]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "grid.partial"
            batch.to_csv(path, index=False, float_format="%.12g")
            frame, remaining = r.resume_grid(path, jobs)
            self.assertEqual(remaining, jobs[2:])
            np.testing.assert_allclose(frame.inner, batch.inner)
            for bad in [
                pd.concat([batch, batch]),
                batch.iloc[:-1],
                batch.assign(dropout=0.25),
                batch.assign(held="other"),
                batch.assign(inner=np.nan),
            ]:
                bad.to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    r.resume_grid(path, jobs)

    def test_graph_extent(self):
        xy = np.indices((15, 15)).reshape(2, -1).T
        x = np.random.default_rng(2473).normal(size=(len(xy), 5))
        narrow = r.graph.inputs("n", xy, x, "rank", "long", "graph")
        broad = r.graph.inputs("n", xy, x, "rank", "extended", "graph")
        self.assertEqual(narrow.edges[1]._nnz(), len(xy) * 60)
        self.assertEqual(broad.edges[1]._nnz(), len(xy) * 160)
        matrix = broad.edges[1].to_dense().numpy()
        self.assertTrue((np.diag(matrix) == 0).all())
        np.testing.assert_allclose(matrix.sum(1), 1, atol=1e-6)

    def test_reproduction_guard(self):
        grid = pd.read_csv(r.ORIGINAL)
        prior = grid[grid.dropout.eq(0.1) & grid.step.isin(r.CHECKS)].copy()
        r.confirm(prior, grid)
        prior.loc[prior["range"].eq("long"), "inner"] += 0.001
        with self.assertRaisesRegex(ValueError, "not reproduced"):
            r.confirm(prior, grid)
