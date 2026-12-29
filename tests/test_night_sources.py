import unittest

import numpy as np
import pandas as pd

from space_temp import night_sources as study


class SourceTest(unittest.TestCase):
    def test_dates_then_movies(self):
        frame = pd.DataFrame({"movie": list("ABCD"), "date": ["a", "a", "b", "c"]})
        pairs = dict(study.selections(frame, 2))
        self.assertNotIn(("A", "B"), pairs)
        self.assertAlmostEqual(sum(pairs.values()), 1.0)
        self.assertAlmostEqual(pairs["C", "D"], 1 / 3)
        self.assertAlmostEqual(pairs["A", "D"], 1 / 6)
        self.assertEqual(dict(study.selections(frame, 1))[("B",)], 1 / 6)
        with self.assertRaises(ValueError):
            list(study.selections(frame, 4))

    def test_training_weights_recover_single_movie_exposure(self):
        frame = pd.DataFrame(
            {"movie": list("ABCDE"), "date": ["a", "a", "b", "c", "c"]}
        )
        for (film,), expected in study.selections(frame, 1):
            weight = sum(
                p / 2 for pair, p in study.selections(frame, 2) if film in pair
            )
            self.assertAlmostEqual(weight, expected)

    def test_training_and_query_never_share_a_date(self):
        query = pd.DataFrame(
            [{"movie": "unseen", "condition": "ablation", "date": "rnd423"}]
        )
        train = pd.DataFrame(
            [
                {
                    "movie": "rnd432xy03",
                    "date": "rnd423",
                    "future": 0.5,
                    "prefix": "rnd432",
                }
            ]
        )
        with self.assertRaises(ValueError):
            list(study.predictions(train, query))
        with self.assertRaises(ValueError):
            list(study.predictions(train, query.assign(date="new", future=0.1)))

    def test_aggregates_score_fits_then_days(self):
        rows = []
        for name, day, error, n in [
            ("a", "1", 1.0, 1),
            ("b", "1", 3.0, 3),
            ("c", "2", 8.0, 4),
            ("d", "3", 4.0, 2),
        ]:
            for offset, probability in [(-0.5, 0.75), (0.5, 0.25)]:
                rows.append(
                    {
                        "movie": name,
                        "date": day,
                        "forecasts": n + 1,
                        "retained": n,
                        "condition": study.CONDITIONS[int(day == "3")],
                        "model": "geometry",
                        "source": study.PAIR,
                        "mae": error + offset,
                        "weight": probability,
                    }
                )
        fits = pd.DataFrame(rows)
        movies, dates, result = study.aggregates(fits)
        self.assertEqual(len(movies), 4)
        self.assertEqual(len(dates), 3)
        all_dates = result[result.scope == "all"].iloc[0]
        self.assertAlmostEqual(all_dates.date_mae, (2 + 8 + 4) / 3 - 0.25)
        self.assertAlmostEqual(all_dates.track_mae, (1 + 9 + 32 + 8) / 10 - 0.25)
        with self.assertRaises(ValueError):
            study.aggregates(fits.iloc[1:])

    def test_require_joint_wins_and_both_conditions(self):
        rows = []
        for i in range(7):
            for method in [study.PAIR, "matched_single", *study.CONTROLS]:
                rows.append(
                    {
                        "date": str(i),
                        "condition": study.CONDITIONS[i // 4],
                        "model": "geometry",
                        "source": method,
                        "mae": 0.5 if method == study.PAIR else 1.0,
                    }
                )
        frame = pd.DataFrame(rows)
        self.assertTrue(study.decisions(frame).passed.item())
        frame.loc[
            frame.condition.eq(study.CONDITIONS[1]) & frame.source.eq("two"), "mae"
        ] = 0.4
        failed = study.decisions(frame)
        self.assertFalse(failed.passed.item())
        self.assertFalse(failed.both_conditions.item())
        self.assertTrue(failed.margin.item())
        self.assertEqual(failed.joint_dates.item(), 4)
        with self.assertRaises(ValueError):
            study.decisions(frame.iloc[:-1])

    def test_locked_forecasts_unchanged_by_held_out_labels(self):
        rows = []
        for i, cond in enumerate(["original", *study.CONDITIONS]):
            for j in range(3):
                for k in range(4):
                    rows.append(
                        {
                            "movie": f"m{i}-{j}",
                            "date": f"d{i}-{j}",
                            "prefix": f"d{i}-{j}",
                            "condition": cond,
                            "two": 1.0,
                            "persistence": 1.1,
                            "depth_mean": k + 1.0,
                            "gap_change": 0.4,
                            "future": 1.15 + k / 10,
                        }
                    )
        df = pd.DataFrame(rows)

        def selected(frame):
            target = frame.date.eq("d1-1")
            return [
                (name, movies, prob, values)
                for name, movies, prob, values in study.predictions(
                    frame[~target], frame[target].drop(columns="future")
                )
            ]

        before = selected(df)
        df.loc[df.date == "d1-1", "future"] = -10
        for a, b in zip(before, selected(df), strict=True):
            self.assertEqual(a[:3], b[:3])
            self.assertNotIn("m1-1", a[1])
            for key, value in a[3].items():
                np.testing.assert_array_equal(value, b[3][key])
