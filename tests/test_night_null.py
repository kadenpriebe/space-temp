"""Verify the static reporter exercise with small deterministic examples."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_null as sim


def example():
    row = SimpleNamespace(history17=16, history5=22, gene="reporter", movie="example")
    rng = np.random.default_rng(33)
    xyz = rng.normal(size=(sim.N, 3))
    sizes = np.linspace(10, 15, sim.N)
    raw = np.arange(25)[:, None] + 3.0 * np.arange(sim.N)[None, :]
    return row, raw, xyz, sizes


class NullTests(unittest.TestCase):
    def test_only_two_pinned_csv_inputs(self):
        with patch.object(sim.atlas.night_epic, "fetch", side_effect=AssertionError):
            roster, history = sim.metadata()
        train, held = sim.atlas.split(roster)
        self.assertEqual((len(train), len(held)), (153, 45))
        self.assertEqual(history.loc[history.movie.isin(held), "history17"].sum(), 7308)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "catalog").mkdir()
            (folder / "catalog/roster.csv").write_text("wrong\n")
            with self.assertRaisesRegex(ValueError, "Changed metadata"):
                sim.metadata(folder)

    def test_static_level_when_errors_vanish(self):
        zero = np.zeros((25, 5))
        level = np.arange(5)
        for scenario in ("white", "ar80", "smooth", "shared"):
            raw = sim.observe(scenario, level, zero, zero, zero)
            np.testing.assert_array_equal(raw, level + zero)
        gain = sim.observe("gain", level, zero, zero, zero)
        np.testing.assert_array_equal(gain[16], level)
        np.testing.assert_allclose(gain[-1] - gain[16], 0.24 * level)
        with self.assertRaises(ValueError):
            sim.observe("unknown", level, zero, zero, zero)

    def test_known_temporal_covariances(self):
        np.testing.assert_allclose(sim.AR @ sim.AR.T, 0.8**sim.LAGS, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            sim.SMOOTH @ sim.SMOOTH.T, np.exp(-(sim.LAGS**2) / 50), atol=2e-12, rtol=0
        )
        eye = np.eye(25)
        zero = np.zeros_like(eye)
        no_level = np.zeros(len(eye))
        common = sim.SMOOTH @ eye
        a = sim.observe("smooth", no_level, common, zero, zero)
        b = sim.observe("shared", no_level, common, zero, zero)
        np.testing.assert_array_equal(a, zero)
        np.testing.assert_allclose(b, np.sqrt(0.45) * common)

    def test_separate_history_and_future_windows(self):
        row, raw, xyz, sizes = example()
        m, y = sim.movie(row, raw, xyz, sizes)
        self.assertEqual(m.x.shape[:2], (16, 17))
        np.testing.assert_allclose(y[:, 1] - y[:, 0], 5 / m.scale)
        raw[20:22] += 1e7
        raw[22:25] += 15
        other, z = sim.movie(row, raw, xyz, sizes)
        np.testing.assert_array_equal(m.x, other.x)
        np.testing.assert_array_equal(m.signal, other.signal)
        np.testing.assert_array_equal(y[:, 0], z[:, 0])
        np.testing.assert_allclose(z[:, 1] - y[:, 1], 15 / m.scale)
        with self.assertRaisesRegex(ValueError, "spread"):
            sim.movie(row, raw * 0, xyz, sizes)

    def test_synthetic_targets_match_production_loader(self):
        row, raw, xyz, sizes = example()
        m, y = sim.movie(row, raw, xyz, sizes)
        lines = ["cellTime,cell,time,blot,x,y,z,size"]
        for i, name in enumerate(m.ids):
            for j, t in enumerate(sim.TIMES):
                if t > 0:
                    lines.append(f"{name}:{17 + t},{name},{17 + t},{raw[j, i]},1,2,3,4")
        actual = sim.change.future(m, ("\n".join(lines) + "\n").encode())
        np.testing.assert_allclose(y, actual)

    def test_matching_design_and_reproducibility(self):
        history = pd.DataFrame(
            [
                {"movie": name, "gene": "g", "history17": 16, "history5": 31}
                for name in ("A", "B")
            ]
        )
        m1, y1 = sim.simulate(history, "white", 123)
        m2, y2 = sim.simulate(history, "white", 123)
        m3, _ = sim.simulate(history, "smooth", 123)
        np.testing.assert_array_equal(y1["A"], y2["A"])
        np.testing.assert_array_equal(m1["A"].x, m2["A"].x)
        np.testing.assert_array_equal(
            m1["A"].x[:, :, 2 : sim.atlas.SELF], m3["A"].x[:, :, 2 : sim.atlas.SELF]
        )
        np.testing.assert_array_equal(m1["A"].ids, m1["B"].ids)
        self.assertFalse(np.array_equal(m1["A"].signal, m1["B"].signal))

    def test_forecasts_keep_evaluation_labels_out(self):
        m, y = sim.movie(*example())
        movies = {"a": m, "b": m}
        with self.assertRaisesRegex(ValueError, "Development"):
            sim.forecasts(movies, ["a"], ["b"], {"a": y, "b": y})
        with self.assertRaisesRegex(ValueError, "Development"):
            sim.forecasts(movies, ["a"], ["a"], {"a": y})
        with patch.object(
            sim.change, "predict", side_effect=lambda x, y, w, q: q[:, 0]
        ) as model:
            pred = sim.forecasts(movies, ["a"], ["b"], {"a": y})
        self.assertEqual(model.call_count, len(sim.change.MODES))
        self.assertEqual(set(pred), {"b"})
        self.assertEqual(pred["b"].shape, (16, 10))
        np.testing.assert_array_equal(pred["b"].index, m.ids)
        np.testing.assert_array_equal(pred["b"].ordered, pred["b"].reversed)


if __name__ == "__main__":
    unittest.main()
