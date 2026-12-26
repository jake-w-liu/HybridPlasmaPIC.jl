"""The production comparison must reject a changed policy or a shifted trace."""

import contextlib
import io
import unittest
from unittest.mock import patch

import verify_campaign as checks


class Campaign(unittest.TestCase):
    def test_corruptions(self):
        folder = checks.HERE / "campaign"
        read = checks.read
        for stem, key, value, reason in (
            ("validation_summary", "notes", "fixed_offset", "step options"),
            ("validation_summary", "tolerance", "1", "summary does not match"),
            ("25_leroy1982_table1_histories", "overshoot", "0", "crossing mismatch"),
            ("25_leroy1982_table4_MA_10_histories", "time_Omega_ci", "2.1", "cadence"),
        ):

            def corrupt(path, stem=stem, key=key, value=value):
                rows = read(path)
                if path.stem == stem:
                    rows[0][key] = value
                return rows

            with (
                self.subTest(key=key),
                contextlib.redirect_stdout(io.StringIO()),
                patch.object(checks, "read", corrupt),
                self.assertRaisesRegex(ValueError, reason),
            ):
                checks.campaign(folder)


if __name__ == "__main__":
    unittest.main()
