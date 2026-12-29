import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from space_temp import night_scorecard as s


class EnforcePlan(unittest.TestCase):
    def test_require_both_donor_medians_strictly_higher(self):
        data = {**s.LIMITS, "D": Decimal(".8")}
        self.assertFalse(s.protein("s", "m", data)["passed"])
        self.assertTrue(s.protein("s", "m", {**data, "A+B": Decimal(".71")})["passed"])

    def test_both_movie_and_date_required(self):
        self.assertTrue(s.brightness("s", "m", s.MAX_ERROR)["passed"])
        for key in s.MAX_ERROR:
            scores = {**s.MAX_ERROR, key: s.MAX_ERROR[key] + Decimal("0.00000001")}
            self.assertFalse(s.brightness("s", "m", scores)["passed"])

    def test_reject_ambiguous_or_missing_control(self):
        one = {"y": "0.9", "id": "3"}
        for rows in [[], [one, one], [dict(one, y="nan")], [dict(one, y="bad")]]:
            with self.assertRaises(ValueError):
                s.value(rows, "y", id=3)

    def test_budget_and_mask_must_match(self):
        table = [
            {
                "phase": p,
                "mask": m,
                "sites": n,
                "policy": policy,
                "model": model,
                "rho": v,
            }
            for p in ["original", "fresh"]
            for m in s.MASKS
            for n in ["15", "30"]
            for policy, model, v in [
                ("active", "mixed", "0.72"),
                ("coverage", "mixed", "0.71"),
                ("coverage", "old", "0.70"),
            ]
        ]
        gain = s.gains(table, "active", "mixed", "old")
        self.assertEqual(gain["original_region_same"], s.MARGIN)
        self.assertEqual(gain["fresh_scattered_reference"], Decimal(".02"))
        with self.assertRaises(ValueError):
            s.gains(table[1:], "active", "mixed", "old")


class AggregateIntegrity(unittest.TestCase):
    root = Path("results/night")

    def reject_change(self, check, study, table, update, **where):
        # Edit only an in-memory copy of one published row.
        read = s.read
        rows = read(self.root, study, table)
        (row,) = s.matching(rows, **where)
        row.update(update)

        def altered(root, name, part="summary"):
            if (name, part) == (study, table):
                return rows
            return read(root, name, part)

        with patch.object(s, "read", altered), self.assertRaises(ValueError):
            list(check(self.root))

    def test_original_reference_for_each_layout(self):
        self.reject_change(
            s.maps, "rna", "summary", {"rho": "0.7"}, inputs="original", rule="ensemble"
        )
        self.reject_change(
            s.maps, "graph", "medians", {"rho": "0.7"}, method="original", held="D"
        )
        self.reject_change(
            s.maps, "range", "summary", {"rho": "0.7"}, method="original"
        )

    def test_first_two_forecasts_also_require_original_movies(self):
        self.reject_change(
            s.movies,
            "time",
            "summary",
            {"mae": "0"},
            holdout="movie",
            model="robust_blend",
        )
        self.reject_change(
            s.movies,
            "sequence",
            "folds",
            {"n": "22"},
            split="movie",
            mode="sequence",
            movie="t20201203xy37",
        )

    def test_date_excludes_both_december_movies(self):
        self.reject_change(
            s.movies,
            "robust",
            "folds",
            {"train_n": "35"},
            split="date",
            model="robust",
            movie="t20201203xy37",
        )

    def test_donors_and_paired_contrasts_must_agree(self):
        self.reject_change(
            s.feedback,
            "boundary",
            "donors",
            {"rho": "0.89"},
            phase="original",
            mask="region",
            policy="feedback",
            model="mixed",
            sites=15,
            donor="D",
        )
        self.reject_change(
            s.feedback,
            "learn",
            "paired",
            {"gain": "0.02"},
            phase="original",
            mask="region",
            against_policy="coverage",
            against_model="mixed",
        )
        self.reject_change(
            s.feedback,
            "pairplan",
            "paired",
            {"masks": "256"},
            phase="fresh",
            mask="region",
            policy="feedback",
            against="coverage",
            model="mixed",
        )

    def test_published_scores_consistent_with_details(self):
        table = s.scorecard(self.root)
        methods = {row["study"]: row["method"] for row in table["forecast"]}
        self.assertEqual(methods["robust"], "robust")
        self.assertEqual(methods["support"], "local_weight")
        # Rounding the two means first gives 0.01012021 on this row.
        (plan,) = (r for r in table["feedback"] if r["study"] == "pairplan")
        self.assertEqual(plan["fresh_region_same"], Decimal("0.01012020"))
