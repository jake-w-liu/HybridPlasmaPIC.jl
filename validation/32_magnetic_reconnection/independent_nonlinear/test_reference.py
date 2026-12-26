"""Small analytic controls for the independent Case 32 integration."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import compare as model


class ReferenceTests(unittest.TestCase):
    def test_periodic_spline(self):
        # Unwrap each stencil locally to check constant and linear reproduction.
        n = model.NX
        x = np.array([-0.5, 0.0, 0.25, n - 0.25, n + 0.5])
        nodes, weights = model.spline(x, n)
        self.assertTrue(np.all((0 <= nodes) & (nodes < n)))
        self.assertTrue(np.all(weights >= 0))
        distance = (nodes - x + n / 2) % n - n / 2
        np.testing.assert_allclose(weights.sum(axis=0), 1, rtol=0, atol=1e-15)
        np.testing.assert_allclose((weights * distance).sum(axis=0), 0, atol=1e-15)

    def test_force_free_hyperresistivity(self):
        # Curl B = k B. Uniform cold ions stay at rest while the field decays
        # at the analytic rate eta_H k^4. The field varies along x.
        x, y = np.meshgrid(np.arange(model.NX) * model.DX, np.arange(model.NY) * model.DY)
        markers = np.repeat(np.stack([x.ravel(), y.ravel()]), 8, axis=1)
        velocity = np.zeros((3, model.MARKERS))
        weights = np.full(model.MARKERS, model.DX * model.DY / 8)
        k = 6 * np.pi / model.LENGTH
        magnetic = np.stack([np.zeros_like(x), np.sin(k * x), np.cos(k * x)])
        rates, density, electric, _ = model.evaluate((markers, velocity, magnetic), weights)
        # One node accumulates up to 8 particles from each of 4 x 4 cells.
        np.testing.assert_allclose(density, 1, rtol=0, atol=8 * 16 * np.finfo(float).eps)
        np.testing.assert_allclose(density.mean(), 1, rtol=0, atol=2e-15)
        np.testing.assert_allclose(rates[1], 0, atol=1e-14)
        np.testing.assert_allclose(electric, 1e-3 * k**3 * magnetic, rtol=0, atol=1e-14)
        np.testing.assert_allclose(rates[2], -1e-3 * k**4 * magnetic, rtol=0, atol=1e-13)

        # A y derivative can put current on the x Nyquist plane. The full
        # Laplacian must keep the x contribution to its diffusion.
        alternating = (-1.0) ** np.arange(model.NX)[None, :]
        magnetic.fill(0)
        magnetic[2] = alternating * np.sin(k * y)
        _, _, _, diffusion = model.evaluate((markers, velocity, magnetic), weights)
        current = k * alternating * np.cos(k * y)
        expected = 1e-3 * (k**2 + (np.pi / model.DX) ** 2) * current
        np.testing.assert_allclose(diffusion[0], expected, rtol=0, atol=1e-14)
        np.testing.assert_allclose(diffusion[1:], 0, atol=1e-14)

    def test_lower_sheet_flux_across_periodic_seam(self):
        # A = sin(qy)(delta cos(qx) - 1) has extrema in its valley 2 delta apart.
        q = 2 * np.pi / model.LENGTH
        x = q * (np.arange(model.NX)[None, :] * model.DX + 0.13)
        y = q * (np.arange(model.NY)[:, None] * model.DY - 0.23)
        bx = q * np.cos(y) * (0.3 * np.cos(x) - 1)
        by = 0.3 * q * np.sin(y) * np.sin(x)
        magnetic = np.stack([bx, by, np.zeros_like(bx)])
        self.assertAlmostEqual(model.flux(magnetic), 0.6, places=13)
        with self.assertRaises(ValueError):
            model.flux(np.zeros_like(magnetic))

    def test_incomplete_input_and_incompatible_time_grid(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "partial.bin"
            path.write_bytes(b"short")
            with self.assertRaisesRegex(ValueError, "wrong size"):
                model.read_sample(path)
            data = np.zeros(6 * model.MARKERS + 7 * model.CELLS, dtype="<f8")
            data[-1] = np.nan
            data.tofile(path)
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                model.read_sample(path)
        with self.assertRaisesRegex(ValueError, "half time"):
            model.integrate(None, None, 641)


if __name__ == "__main__":
    unittest.main()
