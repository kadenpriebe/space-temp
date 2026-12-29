import contextlib
import io
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from space_temp import night_panel as npanel
from space_temp import sweep_links as baseline
from space_temp.night_rna import Section
from space_temp.transfer import panel, ranks


def examples():
    rng = np.random.default_rng(82)
    xy = np.indices((8, 8)).reshape(2, -1).T
    return [
        Section(
            code,
            code[0],
            xy,
            csr_matrix(rng.poisson(2, (64, 80))),
            rng.random((64, len(panel))),
        )
        for code in ("A1", "A2", "D1")
    ]


class NightPanelTests(unittest.TestCase):
    def test_greedy_pursuit_rejects_duplicate_profiles(self):
        rng = np.random.default_rng(15)
        x = npanel.normalize(rng.normal(size=(90, 35)))
        x[:, 1] = x[:, 0]
        scores = np.linspace(1, 0.1, 35)
        for labels in (None, x[:, [0]]):
            chosen = npanel.greedy(x, scores, labels=labels)
            self.assertEqual(len(set(chosen)), 22)
            self.assertEqual(chosen[0], 0)
            self.assertNotIn(1, chosen)

    def test_matched_sets_are_exclusive_and_drawn_without_replacement(self):
        means = 2.0 ** np.repeat(np.arange(22), 2)
        original = np.arange(0, 44, 2)
        choices, gaps = npanel.match(means, original, np.random.default_rng(24))
        self.assertEqual(len(set(choices)), 22)
        self.assertFalse(set(original) & set(choices))
        np.testing.assert_array_equal(gaps, np.zeros(22))

    def test_protein_labels_leave_unsupervised_and_control_sets_unchanged(self):
        a = examples()[0]
        with patch.object(npanel, "CONTROLS", 2):
            before, _ = npanel.select([a], 55)
            changed, _ = npanel.select([replace(a, y=np.roll(a.y, 5, axis=0))], 55)
        for rule, subset in before.items():
            self.assertEqual(len(set(subset)), 22)
            if rule[0].startswith("spatial"):
                np.testing.assert_array_equal(subset, changed[rule])
        self.assertFalse(
            np.array_equal(before["supervised", 0], changed["supervised", 0])
        )
        np.testing.assert_array_equal(
            before["anchored", 0][:9], np.flatnonzero(npanel.MARKERS)
        )

    def test_test_donor_cannot_influence_any_panel(self):
        fields = examples()
        d = fields[-1]
        alt = replace(
            d,
            counts=csr_matrix(np.random.default_rng(124).poisson(30, d.counts.shape)),
            y=-d.y,
        )
        names = pd.DataFrame({"id": np.arange(80), "symbol": np.arange(80)})
        with (
            patch.object(npanel, "CONTROLS", 1),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            _, choices, matches = npanel.run(fields, names)
            _, altchoices, altmatches = npanel.run(fields[:-1] + [alt], names)
        pd.testing.assert_frame_equal(
            choices.query("held_out=='D'"), altchoices.query("held_out=='D'")
        )
        pd.testing.assert_frame_equal(
            matches.query("held_out=='D'"), altmatches.query("held_out=='D'")
        )

    def test_panel_only_normalization_does_not_use_unobserved_transcripts(self):
        a = examples()[0]
        other = a.counts.toarray()
        other[5:, 22:] *= 100
        maps = [npanel.Map(f) for f in (a, replace(a, counts=csr_matrix(other)))]
        cols = np.arange(22)
        original, altered = [m.design(cols, "panel") for m in maps]
        np.testing.assert_array_equal(original, altered)
        f, g = [m.design(cols, "library") for m in maps]
        self.assertFalse(np.allclose(f, g))

    def test_multiscale_design_and_predictions_match_first_search(self):
        a, b, d = examples()
        cols = np.arange(22)
        ref = "spatial/rank_standard"
        inputs = [npanel.Map(f).design(cols, "library") for f in (a, b, d)]
        original = [baseline.features(f.xy, f.rna(cols))[ref] for f in (a, b, d)]
        for x, z in zip(inputs, original, strict=True):
            np.testing.assert_allclose(x, z, atol=1e-12)
        fit = [
            ({ref: x}, ranks(f.y)) for f, x in zip([a, b], original[:2], strict=True)
        ]
        pred = npanel.predict(inputs[:2], [ranks(a.y), ranks(b.y)], inputs[-1:])
        expected = np.mean(
            [
                ranks(baseline.predict(fit, [{ref: original[-1]}], (ref, p))[0])
                for p in baseline.PENALTIES
            ],
            axis=0,
        )
        np.testing.assert_allclose(pred[0], expected)


if __name__ == "__main__":
    unittest.main()
