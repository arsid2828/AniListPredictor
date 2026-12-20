import unittest
from datetime import date

import pandas as pd

from src.analytics import compute_annual_episode_goal


class AnnualEpisodeGoalTests(unittest.TestCase):
    def test_pace_uses_previous_days_and_counts_days_without_activity(self):
        rows = pd.DataFrame([
            (date(2025, 12, 31), "ANIME", 80),
            (date(2026, 1, 1), "ANIME", 2),
            (date(2026, 1, 1), "ANIME", 1),
            (date(2026, 1, 2), "MANGA", 100),
            (date(2026, 1, 3), "ANIME", 10),
            (date(2026, 1, 4), "ANIME", 2),
            (date(2026, 1, 5), "ANIME", 20),
        ], columns=["date", "media_type", "episodes"])

        result = compute_annual_episode_goal(rows, 2026, 1000, as_of=date(2026, 1, 4))
        timeline = result["timeline"]

        self.assertEqual(timeline["episodes_watched"].tolist(), [3, 0, 10, 2])
        self.assertEqual(timeline["watched_before_day"].tolist(), [0, 3, 3, 13])
        self.assertEqual(timeline["days_left"].tolist(), [365, 364, 363, 362])
        self.assertEqual(timeline["required_pace"].tolist(), [1000 / 365, 997 / 364, 997 / 363, 987 / 362])
        self.assertEqual(result["watched"], 15)
        self.assertEqual(result["episodes_left"], 985)
        self.assertEqual(result["days_left"], 362)
        self.assertAlmostEqual(result["required_pace"], 985 / 362)

    def test_leap_year_with_no_activity(self):
        rows = pd.DataFrame([
            (date(2023, 12, 31), "ANIME", 8),
        ], columns=["date", "media_type", "episodes"])

        result = compute_annual_episode_goal(rows, 2024, 1000, as_of=date(2024, 3, 1))
        timeline = result["timeline"]

        self.assertEqual(len(timeline), 61)
        self.assertIn(pd.Timestamp("2024-02-29"), timeline["date"].tolist())
        self.assertEqual(timeline["days_left"].iloc[0], 366)
        self.assertAlmostEqual(timeline["required_pace"].iloc[0], 1000 / 366)
        self.assertEqual(result["watched"], 0)
        self.assertAlmostEqual(result["required_pace"], 1000 / 306)

    def test_goal_reached_keeps_remaining_pace_at_zero(self):
        rows = pd.DataFrame([
            (date(2026, 1, 1), "ANIME", 5),
        ], columns=["date", "media_type", "episodes"])

        result = compute_annual_episode_goal(rows, 2026, 3, as_of=date(2026, 1, 3))

        self.assertEqual(result["timeline"]["required_pace"].tolist(), [3 / 365, 0, 0])
        self.assertEqual(result["watched"], 5)
        self.assertEqual(result["episodes_left"], 0)
        self.assertEqual(result["required_pace"], 0)

    def test_past_year_includes_the_last_day_without_dividing_by_zero(self):
        rows = pd.DataFrame([
            (date(2024, 12, 30), "ANIME", 7),
            (date(2024, 12, 31), "ANIME", 2),
            (date(2025, 1, 1), "ANIME", 100),
        ], columns=["date", "media_type", "episodes"])

        result = compute_annual_episode_goal(rows, 2024, 10, as_of=date(2025, 1, 1))

        self.assertEqual(len(result["timeline"]), 366)
        self.assertEqual(result["timeline"]["required_pace"].iloc[-1], 3)
        self.assertEqual(result["watched"], 9)
        self.assertEqual(result["episodes_left"], 1)
        self.assertEqual(result["days_left"], 0)
        self.assertIsNone(result["required_pace"])

        completed = compute_annual_episode_goal(rows, 2024, 9, as_of=date(2025, 1, 1))
        self.assertEqual(completed["episodes_left"], 0)
        self.assertEqual(completed["required_pace"], 0)


if __name__ == "__main__":
    unittest.main()
