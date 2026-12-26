"""Independent cold-stream calculation and corruptions of retained measurements."""

import contextlib
import io
import re
import unittest

import verify


class Checks(unittest.TestCase):
    def test_cell_deposits(self):
        # Integrate the hat basis over the swept slab by midpoint markers.
        text = (verify.HERE / "crossing-costs.txt").read_text(encoding="utf-8")
        pattern = r"speed = (.*?), excess = (.*?), theory = (.*?), error = (.*?)\)"
        rows = re.findall(pattern, text)
        self.assertEqual(len(rows), 4)
        for i, row in enumerate(rows):
            speed, excess, theory, error = map(float, row)
            self.assertEqual(speed, 4 + 2 * i)
            count = int(speed)
            w, dx = 0.005, 0.15
            expected = (
                2 * w / dx * sum(((j + 0.5) * w - 30e-6) / dx for j in range(count))
            )
            self.assertAlmostEqual(excess, expected, delta=1e-12)
            self.assertAlmostEqual(theory, expected, delta=1e-12)
            self.assertLessEqual(abs(error), 1e-12)

    def test_replay(self):
        for index, changes, reason in (
            (0, {"time": "0.2"}, "cadence"),
            (19, {"potential": "0"}, "short run differs"),
            (102, {"markers": "1"}, "count imbalance"),
            (204, {"inlet_n": "NaN"}, "nonfinite"),
            (204, {"enter_up": "+1", "exit_down": "+1"}, "donor stream"),
        ):
            with self.subTest(changes=changes):
                data = verify.read(verify.HERE / "replay.tsv")
                for key, value in changes.items():
                    data[index][key] = (
                        str(int(data[index][key]) + 1) if value == "+1" else value
                    )
                with self.assertRaisesRegex(ValueError, reason):
                    verify.replay(data)

    def test_crossing(self):
        with contextlib.redirect_stdout(io.StringIO()):
            for key, value, reason in (
                ("seed", "7", "seed or cadence"),
                ("reflected_fraction", "NaN", "reflected_fraction"),
                ("inlet_pe", "1", "fixed pressure drift"),
            ):
                with self.subTest(key=key):
                    data = verify.read(verify.HERE / "crossing.tsv")
                    data[-1][key] = value
                    with self.assertRaisesRegex(ValueError, reason):
                        verify.crossing(data)


if __name__ == "__main__":
    unittest.main()
