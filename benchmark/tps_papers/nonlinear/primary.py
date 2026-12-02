"""Read pinned P3 primary data only. Never open a saved wave trajectory.

The optional beam geometry is a *fresh discretization*, not a field history:
NumPy reproduces the original floating-point knot union/three GL nodes so
that the prescribed, quadrature-weighted beam modes have identical velocities.
No wave equations or physical integrals are evaluated here.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

DRIVER = '48da534e3ade929e55c5e35127a32306fb76e56aef5b51069e772399509cb94c'
HIST = {'history': 'efbed747eab2656d7a9841e6874b9c1d59a91fd9c31ba77f8e39de090718244f',
        'reset': 'a862b1464c800620199a3397a9a9d0269d1f42efd9aeee5deda7e6d7fa6b7cfc'}
SEEDS = {'standard': ('fast744_seed_build_seed', '921d701f8df3c89a17331728a08db03f7e9f3a47e06fd058a425834fd7159c66'),
         'positive': ('fast744_common_positive_seed', '0ba0319a9beab6da794dcb1e9064f5b61e30350d7a570d22f698dddaeea3c17a'),
         'fine': ('fast744_fine_seed_build_seed', '971ed9ecf11a4b25ec6f3b3c6962f6aa49a2284d086db07391e7ef32c5fa3e4a')}


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'input SHA-256 mismatch: {path}')
    return data


def geometry(d, seed_time):
    # Geometry from BeamSpline/grid and beam_response.edge_locations. The two
    # near-coincident fall-corner knots may not be merged: the seed indexes them.
    c = 299792458.
    v0 = d['v0_m_s']
    q = c / v0 * np.sqrt(1 - (1 + np.array([d['emin_kev'], d['emax_kev']]) / 510.99895069)**-2)
    gamma = 1 + d['emax_kev'] / 510.99895069
    qmax = c / v0 * np.sqrt(1 - gamma**-2)
    D = 4*d['length_m']*d['nu_s_inv']/(v0*(d['mirror_ratio']-1))
    muc = np.sqrt(1-1/d['mirror_ratio'])
    end = 160.2
    times = np.unique(np.r_[np.arange(seed_time, end, .00625), end, d['cutoff']+d['fall']])
    grids = []
    for t in times:
        edges = [0., *q, *(-q*muc)]
        for delay in [t-d['cutoff'], t-d['cutoff']-d['fall'], t, t-d['rise']]:
            if delay > 0:
                edges.extend(-2*delay*q*q/(D+np.sqrt(D*D+4*delay*delay*q*q)))
        grids.append(np.unique(np.r_[np.arange(-qmax-1, qmax+1, .008),
                                     np.linspace(-.2, .2, 4001), edges]))
    return times, grids


def prepare(root, branch, seed, out):
    compact = root / 'kinetic_transition/compact_inputs'
    d = json.loads(checked(compact / 'driver.json', DRIVER))
    z = np.load(io.BytesIO(checked(compact / f'fast744_seed_{branch}.npz', HIST[branch])), allow_pickle=False)
    name, digest = SEEDS[seed]
    s = np.load(io.BytesIO(checked(root / f'exploration_next/quasilinear/{name}.npz', digest)), allow_pickle=False)
    if z['schema_version'].item() != 'longitudinal-histogram-v1' or z['t'].item() != 160.1125:
        raise ValueError('wrong seed observation')
    times, grids = geometry(d, float(z['t']))
    knots = np.unique(np.concatenate(grids))
    x, w = np.polynomial.legendre.leggauss(3)
    mid = (knots[1:] + knots[:-1])/2
    half = np.diff(knots)/2
    v = (mid[:, None] + half[:, None]*x).ravel()
    weight = (half[:, None]*w).ravel()
    # Ordered *multiset* matching: adjacent microscopic intervals can round
    # several GL nodes to the same float. A dict/searchsorted on v loses weights.
    indices, j = [], 0
    for point in s['b_v']:
        while j < len(v) and abs(v[j]-point) > 32*np.spacing(max(1., abs(point))):
            j += 1
        if j == len(v):
            raise ValueError(f'fresh geometry does not match prescribed beam seed at {point}')
        indices.append(j)
        j += 1
    if out.resolve().is_relative_to(root.resolve()):
        raise ValueError("refusing to write in the read-only paper archive")
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    lines = []

    def field(key, value):
        lines.append(f'{key} = {json.dumps(value, allow_nan=False)}')

    def binary(key, a):
        a = np.ascontiguousarray(a)
        if a.dtype not in [np.dtype('<f8'), np.dtype('<c16')] or not np.isfinite(a).all():
            raise ValueError(f'invalid array {key}')
        data = a.tobytes()
        (out / (key+'.bin')).write_bytes(data)
        lines.append(f'[arrays.{key}]')
        field('julia_shape', list(reversed(a.shape)))
        field('sha256', hashlib.sha256(data).hexdigest())

    field('schema', 'tps-nonlinear-primary-v1')
    field('branch', branch)
    field('seed', seed)
    field('seed_sha', digest)
    field('hist_sha', HIST[branch])
    field('driver_sha', DRIVER)
    field('numpy', np.__version__)
    field('amplitude', s['amplitude'].item())
    lines.append('[driver]')
    for key in ['v0_m_s', 'nu_s_inv', 'omega_pe_s_inv', 'field_unit_V_m', 'mirror_ratio', 'length_m',
                'amplitude', 'rise', 'cutoff', 'fall', 'emin_kev', 'emax_kev', 'number_flux_index',
                'bath_proton_mass_ratio', 'density_m3', 'temperature_K']:
        field(key, d[key])
    lines.append('[histogram]')
    for key in ['ne', 'ni', 'Ne', 'Ni', 'nref', 't'] + [f'{sp}_{f}' for sp in ['e', 'i']
            for f in ['parallel_mean', 'parallel_variance', 'counts', 'edges', 'cov']]:
        field(key, z[key].tolist())
    for key in ['E', 'e_modes', 'i_modes', 'b_modes', 'e_v', 'i_v', 'b_v', 'k']:
        binary(key, s[key])
    binary('weights', weight[indices])
    binary('times', times)
    for j, grid in enumerate(grids):
        binary('knots'+str(j+1), grid)
    manifest = ('\n'.join(lines)+'\n').encode()
    (out/'inputs.toml').write_bytes(manifest)
    (out/'inputs.sha256').write_text(hashlib.sha256(manifest).hexdigest()+'\n')
    print(f'{branch}/{seed}: {len(indices)} prescribed beam nodes, {len(times)} fresh knot grids')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, help='priority3_complete directory')
    p.add_argument('branch', choices=HIST)
    p.add_argument('seed', choices=SEEDS)
    p.add_argument('out', type=Path, help='new private evidence directory')
    a = p.parse_args()
    prepare(a.root, a.branch, a.seed, a.out)
