"""Post-fit minima are an inventory, not just a list of individually plausible phases."""
from pathlib import Path
import sys
import unittest

import numpy as np

# Other benchmark suites also have a verify.py; use the qualified name when
# a test runner collects them into the same interpreter.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare.verify import acoustic_phases, checked_minima


class AcousticMinima(unittest.TestCase):
    def test_omitted_duplicate_and_absent_minima(self):
        phases = acoustic_phases(lambda v: (v - 0.031) * (v - 0.041) * (v - 0.051))
        np.testing.assert_allclose(phases, (0.031, 0.051), rtol=0, atol=1e-11)

        def reported(*xs):
            return dict(n_acoustic_minima=len(xs), acoustic_minima=[dict(phase=x) for x in xs])

        self.assertEqual(len(checked_minima(reported(*phases), phases)), 2)
        for wrong in (reported(), reported(phases[0]), reported(phases[0], phases[0])):
            with self.assertRaisesRegex(ValueError, 'minimum inventory'):
                checked_minima(wrong, phases)
        self.assertEqual(checked_minima(reported(), acoustic_phases(lambda v: 0.04 - v)), [])


if __name__ == '__main__':
    unittest.main()
