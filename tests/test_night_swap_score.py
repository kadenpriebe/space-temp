"""Synthetic checks for the second stage of the assignment experiment."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_swap as s
from space_temp import night_swap_score as scores
from space_temp import night_teague as t
from space_temp import night_visit as v
from space_temp import night_visit_score as visit


def synthetic():
    rng = np.random.default_rng(987)
    frame = pd.DataFrame(
        {
            "hour": s.HOUR,
            "mode": "current_cells",
            "movie": np.repeat(np.arange(6), 3),
            "well": np.repeat([1, 2], 9),
            "marker": np.tile(t.MARKERS, 6),
            "units": 10,
            "tracking": 0.21,
            "current": 0.25,
        }
    )
    methods = {}
    for name in s.HISTORIES:
        methods[name] = frame.current.to_numpy() + 0.05
        methods[name + "_original"] = np.zeros(18) + 0.15
        methods[name + "_local"] = np.zeros(18) + 0.22
        methods.update({key: rng.random(18) for key in scores.draw_names(name)})
    return pd.concat([frame, pd.DataFrame(methods)], axis=1)


def example():
    frame = synthetic()
    rows = pd.concat(
        [frame.assign(mode=mode) for mode in ["current_cells", *scores.CHECKS]]
    )
    result = scores.compact(visit.summarize(rows), ["scope", "mode", "units"])
    return result[result.model.eq("ordered")].copy()


class ScoreTests(unittest.TestCase):
    def test_data_lock_is_checked_before_outcomes(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for key in ("assignments", "balance", "predictions"):
                source = {key: pd.DataFrame({"value": [1]})}
                v.write(source, folder)
                source[key].loc[0, "value"] = 2
                with (
                    patch.object(s, "freeze", return_value=(source, None, None)),
                    patch.object(scores.h, "endpoints") as labels,
                ):
                    with self.assertRaisesRegex(ValueError, "Frozen swap"):
                        scores.score(folder, folder)
                    labels.assert_not_called()

    def test_random_quantiles_follow_whole_draws(self):
        fields = synthetic()
        raw = visit.summarize(fields)
        draws = scores.random_scores(raw)
        compact = scores.compact(raw, ["mode", "scope", "units"])
        for name in s.HISTORIES:
            totals = draws[draws.scope.eq("all")]
            expected = fields[scores.draw_names(name)].to_numpy().mean(0)
            np.testing.assert_allclose(totals[name], expected)
            values = compact[compact.model.eq(name) & compact.scope.eq("all")]
            np.testing.assert_allclose(
                values[["random_p05", "random_median", "random_p95"]].to_numpy()[0],
                np.percentile(expected, [5, 50, 95]),
            )

    def test_each_well_retains_half_weight_after_field_omission(self):
        fields = synthetic()
        fields.loc[fields.well == 1, "ordered"] = 0.0
        fields.loc[fields.well == 2, "ordered"] = 1.0
        tab = scores.omissions(fields)
        np.testing.assert_allclose(tab[tab.model.eq("ordered")].own, 0.5)
        self.assertEqual(set(tab.units), {50})

    def test_gain_checks_are_joint_and_robustness_is_additional(self):
        data = example()
        result = scores.decision(data)
        self.assertEqual((result["primary"], result["robust"]), ("pass", "pass"))
        for field in ("vs_local", "vs_current"):
            for mode in scores.CHECKS:
                subset = data.copy()
                subset.loc[subset["mode"] == mode, field] = 0
                result = scores.decision(subset)
                self.assertEqual(result["primary"], "pass")
                self.assertEqual(result["robust"], "miss")
            for scope in ["well1", "well2", "all"]:
                subset = data.copy()
                subset.loc[subset.scope.eq(scope), field] = 0.0
                self.assertEqual(scores.decision(subset)["primary"], "miss")
            subset = data.copy()
            subset.loc[subset.scope.isin(t.MARKERS[:2]), field] = 0
            self.assertEqual(scores.decision(subset)["primary"], "miss")

    def test_small_subgroup_can_be_inconclusive_while_primary_passes(self):
        data = example()
        data.loc[data["mode"].eq("closer"), "vs_local"] = np.nan
        result = scores.decision(data)
        self.assertEqual(result["primary"], "pass")
        self.assertEqual(result["robust"], "inconclusive")
        data.loc[data.scope.eq("well2"), "vs_current"] = np.nan
        self.assertEqual(scores.decision(data)["primary"], "inconclusive")

    def test_field_reproduction_includes_the_scores_and_roster(self):
        fields = synthetic()
        replay = pd.concat(
            [fields.assign(mode=mode) for mode in scores.REPEAT], ignore_index=True
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fields.csv"
            replay.rename(columns={"selected5_original": "reassigned"}).to_csv(
                path, index=False
            )
            scores.verify_scores(replay, path)
            for key in ("units", "ordered", "selected5_original"):
                modified = replay.copy()
                modified.loc[4, key] += 1
                with self.assertRaisesRegex(ValueError, "visit scores"):
                    scores.verify_scores(modified, path)


if __name__ == "__main__":
    unittest.main()
