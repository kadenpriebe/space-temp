"""Synthetic live graphs exercise the separation of history and follow-up."""

import hashlib
import unittest
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from space_temp import night_teague as t


def fixture(n=19, m=4, *, omit=(), extra=()):
    """Four parallel cell paths. Local IDs start at one in every frame."""
    live = []
    for i in range(n):
        u = np.arange(m) + 10.0 * i
        channels = np.column_stack([u, u + 1.0])
        live.append(
            SimpleNamespace(
                NCratio=channels + 0.1,
                nucLevel=channels + 0.2,
                cytLevel=channels + 0.3,
                XY=channels + 0.4,
                nucArea=u + 1.0,
                nucMajorAxis=u + 2.0,
                nucMinorAxis=u + 3.0,
                nucCircularity=u + 4.0,
                nucOrientation=u + 5.0,
                nucZ=u + 6.0,
            )
        )
    edges = [(a, a + m) for a in range((n - 1) * m) if a not in omit]
    edges = sorted([*edges, *extra])
    src, dest = np.asarray(edges).T
    data = [None] * 233
    data[2] = np.full(n, m)
    data[3] = live
    data[11] = dest
    data[12] = np.r_[0, np.cumsum(np.bincount(src, minlength=m * n))]
    data[22] = (np.repeat(np.arange(n) + 1, m), np.tile(np.arange(m) + 1, n))
    data[-39] = ["a", "b", "c", "d"]
    data[-25] = ["DAPI", *t.MARKERS]
    return data


def registration():
    return {1: [1], 2: [0], 3: [2]}, {1: True, 2: False}, np.arange(9.0).reshape(3, 3)


def views(data):
    w = t.window(t._graph(data, t.TRAIN, 1, 13))
    g = t._graph(data, t.TRAIN, 1, 19)
    return w, g


class TeagueTests(unittest.TestCase):
    def test_context_and_frame_local_indices(self):
        data = fixture()
        data[3][5].NCratio[2, 1] = np.nan
        data[3][0].nucLevel[0, 0] = np.nan
        w, g = views(data)
        self.assertEqual(w.x.shape, (3, 13, len(t.FEATURES)))
        self.assertEqual(w.movie, "210827_F01")
        self.assertEqual(w.well, 1)
        self.assertEqual(w.ids.tolist(), [1, 2, 4])
        self.assertEqual(w.frames.tolist(), list(range(1, 14)))
        self.assertTrue(np.isnan(w.h2b[0, 0]))
        self.assertEqual(w.smad4[-1, -1], 124.1)
        self.assertEqual(len(w.all_cells[5]), 4)
        for k, ids in enumerate(w.cell_ids.T):
            np.testing.assert_equal(w.all_cells[k][ids - 1], w.x[:, k])
        self.assertEqual(g.frame[0], 1)
        self.assertEqual(g.cell_id[-1], 4)

    def test_four_hours_or_two_are_observation_windows(self):
        graph = t._graph(fixture(31), t.TRAIN, 1, 25)
        self.assertEqual(t.window(graph, 4).frames.tolist(), list(range(1, 26)))
        self.assertEqual(t.window(graph).frames.tolist(), list(range(13, 26)))
        with self.assertRaises(ValueError):
            t.window(graph, 3)
        with self.assertRaises(ValueError):
            t.graphs(Path("unused"), t.TRAIN, t.FRAMES[t.TRAIN] - 5)

    def test_unseen_daughter_and_all_later_observations_cannot_change_the_prefix(self):
        original, _ = views(fixture())
        data = fixture(omit=[12 * 4 + 1], extra=[(11 * 4, 13 * 4 + 1)])
        changed, full = views(data)
        # A later outgoing edge from a past node makes a branch visible only after cutoff.
        self.assertEqual(t.fingerprint(changed), t.fingerprint(original))
        later = t._resolve(full, changed, registration(), "history")
        self.assertEqual(later.status[:2].tolist(), ["branch", "interrupted"])
        data[3][13:] = [None] * 6
        data[-5] = data[-11] = data[-25] = None
        prefix = t._graph(data, t.TRAIN, 1, 13)
        self.assertEqual(t.fingerprint(t.window(prefix)), t.fingerprint(original))
        self.assertTrue((prefix.edges < len(prefix.frame)).all())
        data[3][0].XY[0, 0] += 1
        self.assertNotEqual(
            t.fingerprint(t.window(t._graph(data, t.TRAIN, 1, 13))),
            t.fingerprint(original),
        )

    def test_no_sister_or_skipped_links_before_cutoff(self):
        # The first cell divides. A different cell skips a frame.
        data = fixture(omit=[1, 2, 6], extra=[(0, 5), (2, 10)])
        w, _ = views(data)
        self.assertEqual(w.ids.tolist(), [4])

    def test_resolver_retains_missing_and_uses_only_registered_markers(self):
        w, g = views(fixture())
        scored = t._resolve(g, w, registration(), "history")
        self.assertEqual(
            scored.status.tolist(), ["ok", "ok", "outside_history", "unregistered"]
        )
        self.assertEqual(scored.verified.tolist(), [True, False, False, False])
        np.testing.assert_equal(scored.y[:2], [[3.0, 4.0, 5.0], [0.0, 1.0, 2.0]])
        self.assertTrue(np.isnan(scored.y[2:]).all())
        expanded = t._resolve(g, w, registration(), "registered")
        self.assertEqual(expanded.status.tolist(), ["ok", "ok", "ok", "unregistered"])
        np.testing.assert_equal(expanded.y[2], [6.0, 7.0, 8.0])

    def test_ambiguous_or_incomplete_marker_panels_are_missing(self):
        w, g = views(fixture())
        by_live, known, markers = registration()
        markers[0, 1] = np.nan
        by_live[1] = [1, 2]
        scored = t._resolve(g, w, (by_live, known, markers), "history")
        self.assertEqual(scored.status[:2].tolist(), ["ambiguous", "nonfinite"])
        self.assertTrue(np.isnan(scored.y).all())

    def test_stored_history_and_live_and_fixed_records_must_agree(self):
        data = fixture()
        w, g = views(data)
        markers = np.arange(8.0).reshape(2, 4)
        data[31 * 4 + 4] = SimpleNamespace(labels=np.array([3, 8]), nucLevel=markers)
        data[-5] = [np.array([2, 1])]
        tr = SimpleNamespace(
            CellIdxs=np.ones(19),
            Time=np.arange(19) + 1,
            labels=8,
            XY=np.stack([r.XY[0] for r in data[3]]),
            NCratio=np.stack([r.NCratio[0] for r in data[3]]),
            fateMarkers=markers[1].copy(),
            verified=1,
        )
        data[-11] = [[tr]]
        resolved = t._resolve(g, w, t._registration(data, g), "history")
        np.testing.assert_equal(resolved.y[0], [5.0, 6.0, 7.0])
        tr.fateMarkers[1] += 1
        with self.assertRaises(ValueError):
            t._registration(data, g)

    def test_no_mixed_dates_or_duplicate_fields_or_modified_inputs(self):
        w, _ = views(fixture())
        with self.assertRaises(ValueError):
            t.resolve(".", [w, replace(w, date=t.TEST, field=2)])
        with self.assertRaises(ValueError):
            t.resolve(".", [w, w])
        with (
            patch.object(t, "_payload", return_value=fixture()),
            patch.dict(t.FRAMES, {t.TRAIN: 19}),
        ):
            w.x[0, 1, 2] += 1
            with self.assertRaisesRegex(ValueError, "roster"):
                t.resolve(".", [w])

    def test_fetch_verifies_both_new_and_cached_bytes(self):
        data = b"verified"
        with (
            TemporaryDirectory() as folder,
            patch.dict(
                t.RELEASE, {t.TRAIN: (len(data), hashlib.sha256(data).hexdigest())}
            ),
            patch.object(
                t.urllib.request, "urlopen", return_value=BytesIO(data)
            ) as request,
        ):
            path = t.fetch(folder, t.TRAIN)
            self.assertEqual(path, t.fetch(folder, t.TRAIN))
            path.write_bytes(b"modified")
            with self.assertRaises(ValueError):
                t.fetch(folder, t.TRAIN)
            request.assert_called_once()


if __name__ == "__main__":
    unittest.main()
