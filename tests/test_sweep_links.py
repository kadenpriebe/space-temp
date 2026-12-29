import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from space_temp import sweep_links as sl
from space_temp.links import analyze
from space_temp.transfer import ranks


def examples():
    xy = np.indices((8, 8)).reshape(2, -1).T
    rng = np.random.default_rng(424)
    return [
        sl.Field(key, key[0], xy, rng.random((64, 4)), rng.random((64, 2)))
        for key in ("A1", "A2", "B1")
    ]


class LinkSearchTests(unittest.TestCase):
    def test_single_training_field_is_partitioned_before_encoding(self):
        train = examples()[-1:]
        chunks = sl.inner_fields(train)
        self.assertEqual([len(c.xy) for c in chunks], [16] * 4)
        self.assertEqual(len(np.unique(np.vstack([f.xy for f in chunks]), axis=0)), 64)
        for chunk, (features, y) in zip(chunks, sl.encode(chunks), strict=True):
            idx = cKDTree(chunk.xy).query(chunk.xy, k=5)[1][:, 1:]
            q = ranks(chunk.x)
            np.testing.assert_allclose(
                features["spatial/four"][:, 4:], q[idx].mean(axis=1)
            )
            np.testing.assert_allclose(y, ranks(chunk.y))

    def test_selection_excludes_coordinate_controls(self):
        field = examples()[0]
        scores = [
            ((key, lam), 1.0 if key.startswith("coord/") else 0.0)
            for key in sl.features(field.xy, field.x)
            for lam in sl.PENALTIES
        ]
        plans = sl.plans(sorted(scores, key=lambda item: -item[1]))
        self.assertEqual(len(scores), 210)
        self.assertEqual(len(plans["molecular_ensemble"]), 5)
        self.assertTrue(
            all(not k.startswith("coord/") for k, _ in plans["molecular_ensemble"])
        )

    def test_held_out_outcomes_cannot_change_selection_or_predictors(self):
        fields = examples()
        target = fields[-1]
        flipped = sl.Field(target.name, target.donor, target.xy, target.x, -target.y)
        with (
            patch.object(sl, "PENALTIES", (0.005,)),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            rows, picks = sl.run("test", fields, ["X", "Y"])
            neg, other = sl.run("test", fields[:-1] + [flipped], ["X", "Y"])
        self.assertEqual(
            [r for r in picks if r[1] == "B"], [r for r in other if r[1] == "B"]
        )
        np.testing.assert_allclose(
            [r[-1] for r in rows if r[1] == "B"],
            [-r[-1] for r in neg if r[1] == "B"],
            atol=1e-10,
        )
        data = {f.name: (f.donor, (f.xy, f.x, f.y)) for f in fields}
        ref = analyze(data, ["X", "Y"], "test").set_index(["image", "target"])
        for _, _, image, policy, target, rho in rows:
            if policy.startswith("original_"):
                self.assertAlmostEqual(rho, ref.loc[(image, target), policy[9:]])

    def test_projection_removes_within_field_position_terms(self):
        field = examples()[0]
        pos = sl.features(field.xy, field.x)["coord/only"]
        shifted = field.y + 3 + pos @ np.ones((4, 2))
        np.testing.assert_allclose(
            sl.project(shifted, pos), sl.project(field.y, pos), atol=1e-12
        )
        np.testing.assert_allclose(pos.T @ sl.project(field.y, pos), 0, atol=1e-12)

    def test_equal_donor_weight_precedes_target_median(self):
        df = pd.DataFrame(
            [
                ("s", "p", "A", 0, 1.0),
                ("s", "p", "A", 0, 0.0),
                ("s", "p", "B", 0, -1.0),
            ],
            columns=["task", "policy", "held_out", "target", "rho"],
        )
        score, _, _ = sl.summarize(df)
        self.assertEqual(score.iloc[0], -0.25)
