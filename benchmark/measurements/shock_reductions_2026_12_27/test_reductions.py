"""Alter one input at a time in memory. The retained observations stay unchanged."""

import contextlib
import io
import unittest
from unittest.mock import patch

import reduce
import verify_distance
import verify_gradient

TABLE = reduce.HERE / "table1.tsv"
GRADIENT = reduce.HERE / "gradient"
DISTANCE = reduce.HERE / "distance.tsv"
ORIGINAL = GRADIENT / "25_leroy1982_table4_MA_10_histories.tsv"


class Rejections(unittest.TestCase):
    def reject(self, module, method, args, path, key, value, error):
        original_read = reduce.read

        def corrupt(candidate):
            rows = original_read(candidate)
            if candidate == path:
                rows[0][key] = value
            return rows

        with (
            patch.object(module, "read", corrupt),
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(ValueError, error),
        ):
            method(*args)

    def test_table(self):
        for key, value, message in (
            ("seed", "2", "seed or cadence"),
            ("time", "2.1", "seed or cadence"),
            ("overshoot", "NaN", "nonfinite"),
            ("overshoot", "0", "replay differs"),
        ):
            with self.subTest(key=key, value=value):
                self.reject(reduce, reduce.leroy, (TABLE,), TABLE, key, value, message)

    def test_gradient(self):
        for file, key, value, message in (
            ("perp_shock", "tolerance", "9", "changed tolerance"),
            ("averages", "standard_error", "1", "inconsistent summary"),
            ("short_table4_MA_10_histories", "potential", "0", "short window"),
            ("time_histories", "overshoot", "0", "first seed differs"),
        ):
            with self.subTest(key=key):
                self.reject(
                    verify_gradient,
                    verify_gradient.verify,
                    (GRADIENT,),
                    GRADIENT / f"25_leroy1982_{file}.tsv",
                    key,
                    value,
                    message,
                )

    def test_distance(self):
        for key, message in (
            ("count", "marker count"),
            ("potential", "baseline histories differ"),
            ("pressure", "terms fail to add up"),
        ):
            with self.subTest(key=key):
                self.reject(
                    verify_distance,
                    verify_distance.verify,
                    (DISTANCE, ORIGINAL),
                    DISTANCE,
                    key,
                    "0",
                    message,
                )


if __name__ == "__main__":
    unittest.main()
