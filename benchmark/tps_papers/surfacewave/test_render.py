"""Fast tests for the native-table figure renderer (no solver or research archive)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import render


class RenderContract(unittest.TestCase):
    def test_numeric_inputs_and_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp).resolve()
            t = render.Tables(p, p, p)
            f = p/'points.csv'
            f.write_text('k,v\n1,3\n2,-1\n')
            a = t.load('waves/points', 2)
            self.assertEqual(render.series(a, 1, k=2)['v'][0], -1)
            self.assertEqual(len(t.hashes), 1)
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                t.load('waves/points', 3)
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                render.series(a, 1, k=0)
            for text in ('1,nan', '1,arbitrary'):
                f.write_text('k,v\n' + text + '\n')
                with self.assertRaisesRegex(ValueError, 'invalid numeric'):
                    t.load('waves/points', 1)
            (p/'link.csv').symlink_to(f)
            with self.assertRaisesRegex(ValueError, 'local table'):
                t.load('waves/link')
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            render.increasing(np.array([0., 1., 1.]))

    def test_grid_contract_is_not_just_length_and_order(self):
        good = np.linspace(0., 120., 2401)
        render.coordinates(good + 4e-15, good, 'lag')
        swapped = good.copy()
        swapped[[1, 2]] = swapped[[2, 1]]
        for wrong in (good[1:], good[::-1], good + .01, swapped):
            with self.assertRaises(ValueError):
                render.coordinates(wrong, good, 'lag')

    def test_growth_mesh_prefix_and_solved_marginal(self):
        # The marginal is not a prescribed mesh point. Vary the length rather
        # than relying on any particular production cutoff or number of roots.
        mesh = np.geomspace(2.5e-6, 2.5e-5, 25)
        for n in (2, 17):
            k = np.r_[mesh[:n], np.mean(mesh[n-1:n+1])]
            z = np.rec.fromarrays([np.full(n+1, 60), k, np.r_[np.zeros(n), 1]], names='angle,K,marginal')
            np.testing.assert_array_equal(render.growing_branch(z, 60), z)
            for bad in (z[1:], z[::-1], z[:-1]):
                with self.assertRaises(ValueError):
                    render.growing_branch(bad, 60)
            z.K[-1] = mesh[n+1]
            with self.assertRaisesRegex(ValueError, 'bracket'):
                render.growing_branch(z, 60)

    def test_refusal_does_not_publish_or_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp).resolve()
            root = p/'inputs'; root.mkdir()
            taken = p/'taken'; taken.mkdir()
            with self.assertRaisesRegex(ValueError, 'new output'):
                render.render(root, root, root, taken)
            with self.assertRaisesRegex(ValueError, 'outside'):
                render.render(root, root, root, root/'unused')
            with self.assertRaises(FileNotFoundError):
                render.render(root, root, root, p/'absent')
            self.assertEqual(set(p.iterdir()), {root, taken})
            self.assertFalse(any(taken.iterdir()))


if __name__ == '__main__':
    unittest.main()
