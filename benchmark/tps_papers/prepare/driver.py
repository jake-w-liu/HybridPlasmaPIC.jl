"""Decode ONLY prescribed current/density/bath arrays and physical constants.

Usage: driver.py PRIORITY3_COMPLETE FALL. Pinned source bytes -> TOML on stdout.
There is no simulation, archive-module import, histogram or other result input.
"""
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

DRIVERS = {
    '0.15': ('r016_fall_sensitivity/cut160_fall0.15',
             '67c826f259e91fe7387b04ed878120f038adcc0a9b9e0313b0bf3258aea0e941',
             '48da534e3ade929e55c5e35127a32306fb76e56aef5b51069e772399509cb94c'),
    '0.3': ('bath2_r016_branches/cut160_fall0.3',
            '9efc2320483879bc47483f281991b50fafef445ceefc72e7621cb4f7ae3b28fd',
            '7fd5fa12424a3f09c881583d8286aa9a74aeaba25d27e58d92bd743aca75541e'),
    '0.5': ('r016_fall_sensitivity/cut160_fall0.5',
            '95d643ca1180344966a38dc4551299976d561918e26f4574a2ec8ff05a72f2c7',
            '25f0044b418e2ff5da732012df8bb4734c01958fa7dd934c7ad8f89a45a01bcf'),
}


def checked(path, digest):
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError(f'physical input checksum mismatch: {path}')
    return blob


def field(k, v):
    print(k, '=', json.dumps(v, allow_nan=False))


def main(root, fall):
    stem, npz_sha, meta_sha = DRIVERS[fall]
    path = root / 'exploration_next' / 'mirror' / stem
    meta = json.loads(checked(Path(str(path) + '.json'), meta_sha))
    field('driver_path', 'exploration_next/mirror/' + stem + '.npz')
    field('npz_sha256', npz_sha)
    field('json_sha256', meta_sha)
    print('[physical]')
    for k in ('rise', 'cutoff', 'fall', 'amplitude', 'mirror_ratio', 'length_m',
              'v0_m_s', 'nu_s_inv', 'emin_kev', 'emax_kev', 'number_flux_index',
              'bath_proton_mass_ratio', 'omega_pe_s_inv'):
        field(k, meta[k])
    print('[knots]')
    with np.load(io.BytesIO(checked(Path(str(path) + '.npz'), npz_sha)), allow_pickle=False) as z:
        for k in ('t', 'b', 'n_e', 'n_i', 'bath_Az', 'bath_Dparallel', 'bath_Dperp', 'bath_ion_Az'):
            if z[k].ndim != 1:
                raise ValueError(f'non-vector driver field {k}')
            field(k, z[k].tolist())


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2])
