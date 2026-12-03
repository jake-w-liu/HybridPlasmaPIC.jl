"""Small controls for the independent finite-domain count; no production tables."""
import unittest

import numpy as np

from check_broad import mode_factors, reference_counts
from verify_maxwell import mp, tensor_reference


class BroadContour(unittest.TestCase):
    def test_velocity_moments_against_cartesian_tensor(self):
        # Do not use a root here: a determinant residual alone cannot certify
        # the complex phase on the boundary or the separation of the modes.
        v = np.array([-.62+.09j, .003+.0001j, 1.3+1.4j])
        with mp.workdps(60):
            for angle in (0., 67.5, 90.):
                K = .0018
                factors = mode_factors(v, K, angle)
                for j, phase in enumerate(v):
                    matrix = tensor_reference(K, np.deg2rad(angle), K*phase, 1/73440.)
                    target = [matrix[2, 2], np.linalg.det(matrix[:2, :2])/phase**2]
                    np.testing.assert_allclose(factors[:, j], target, atol=2e-12, rtol=2e-12)

    def test_counts_on_both_sides_of_perpendicular_cutoff(self):
        np.testing.assert_array_equal(reference_counts(.0015, 90), [0, 1])
        np.testing.assert_array_equal(reference_counts(.0075, 90), [0, 0])


if __name__ == '__main__':
    unittest.main()
