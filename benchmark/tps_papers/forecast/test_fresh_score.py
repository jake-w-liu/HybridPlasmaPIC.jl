"""Bracket endpoints are point estimates, not fill values or confidence intervals."""

from pathlib import Path
import unittest

from verify_fresh import classify, first_bracket, verify_cohort, verify_margin, when


class Brackets(unittest.TestCase):
    def test_missing_breaks_adjacency(self):
        times = (1.0, 2.0, 3.0, 4.0)
        self.assertIsNone(first_bracket(times, (-1.0, None, 1.0, 2.0)))
        self.assertIsNone(first_bracket(times, (None, None, None, None)))
        self.assertEqual(first_bracket(times, (None, 0.0, 1.0, 2.0)), (2.0, 3.0, 0.0, 1.0))
        self.assertEqual(first_bracket(times, (-1.0, 1.0, -2.0, 1.0)), (1.0, 2.0, -1.0, 1.0))
        self.assertIsNone(first_bracket(times, (2.0, 1.0, 0.5, -0.25)))

    def test_small_difference_must_not_change_bracket_sign(self):
        self.assertEqual(verify_margin(None, None), 0.0)
        self.assertEqual(verify_margin(-1e-9, 0.0), 1e-9)
        with self.assertRaisesRegex(ValueError, "bracket sign"):
            verify_margin(1e-9, -1e-9)
        with self.assertRaisesRegex(ValueError, "missing-minimum"):
            verify_margin(None, 0.0)

    def test_forecasts_can_be_absent(self):
        b = (2.0, 3.0, -0.1, 0.01)
        self.assertEqual(
            [classify(t, b) for t in (1.9, 2.0, 2.5, 3.0, 3.1, None)],
            ["early", "hit", "hit", "hit", "late", "no_forecast"],
        )
        self.assertEqual(classify(None, None), "no_bracket_or_forecast")
        self.assertEqual(classify(2.0, None), "no_bracket")

    def test_time_origins_and_units(self):
        d = {"cutoff": 160.0, "nu_s_inv": 50.0}
        self.assertEqual(
            when(160.125, d), {"tau": 160.125, "tau_minus_cutoff": 0.125, "ms_after_cutoff": 2.5}
        )
        self.assertIsNone(when(None, d))

    def test_partial_or_duplicate_cohort_is_not_36_models(self):
        for keys in ((), (744, 746), (744, 746, 746), (744, 745, 747)):
            with self.assertRaisesRegex(ValueError, "exactly one case"):
                verify_cohort(Path("."), [(s, "", "", "") for s in keys])


if __name__ == "__main__":
    unittest.main()
