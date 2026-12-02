"""Unsolved, pinned P2 physics blocks for the Julia boundary/pole solver.

Run as a child with a private working directory. The archive is never on
sys.path: some upstream modules compile adjacent shared objects at import.
Only the two frozen polarization matrices are read from a numerical archive.
The matrix wire protocol is ASCII dimensions + little-endian complex128 in
Fortran order. Logs use stderr; EOF, bad shape or non-finite data is fatal.
"""
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
import json
import os
import platform
import sys

import numpy as np
import scipy

MANIFEST = '61f76f44c2c0ad78ae38c415d196089aa3383b4496e756273358f2614b6d6d42'
BASIS = 'research_v4/exterior/DILUTE8P6_CORR010_Q320_B150_EM_MIRROR_SENSITIVITY.npz'
CODE_DIRS = ('research_v2/magnetized', 'research_v2/theory', 'research_v2/orbit_galerkin', 'research_v3/contour',
             'research_v3/stationary', 'research_v3/independent_review', 'research_v4/exterior',
             'research_v4/coupled', 'research_v4/stationary', 'research_v4/physics')


def manifest(root):
    data = (root / 'SHA256SUMS').read_bytes()
    if sha256(data).hexdigest() != MANIFEST:
        raise ValueError('unrecognized P2 numerical release')
    return {name: digest for digest, name in (line.split('  ', 1) for line in data.decode().splitlines())}


def checked(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f'source changed: {path.name}')
    return data


def stage(root, work):
    root = root.resolve()
    if work.resolve().is_relative_to(root):
        raise ValueError('working directory must be outside the read-only archive')
    catalog = manifest(root)
    work.mkdir(parents=True, exist_ok=False)
    for name, digest in catalog.items():
        rel = Path(name)
        if rel.parent.as_posix() not in CODE_DIRS or rel.suffix not in {'.py', '.cpp'}:
            continue
        dest = work / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(checked(root / rel, digest))
    import io
    with np.load(io.BytesIO(checked(root / BASIS, catalog[BASIS])), allow_pickle=False) as src:
        return [src[f'{face}_polarization'] for face in ('left', 'right')]


def model(grid, parity, es):
    from global_model import EquilibriumParameters, GlobalSource, Resolution
    eq = EquilibriumParameters(ambient_density=.002, broad_width=8., broad_power=6,
                               barrier_position=4., barrier_width=2/3, corrugation_amplitude=.1,
                               corrugation_wavenumber=3.2, corrugation_width=16/3)
    n, degree, energy, panel, cold = {'coarse': (24, 5, 10, 5., 32),
                                     'fine': (32, 7, 12, 3., 48)}[grid]
    res = Resolution(n=n, degree=degree, length=32., energy_order=energy, energy_panel_width=panel,
                     orbit_degree=degree, exterior_nx=24, exterior_rule='half', cold_nx=cold)
    return GlobalSource(eq, res, parity=parity, omega_c=1.5, ky=.35,
                        electrostatic=es, verbose=False)


def send(out, a):
    a = np.asarray(a, dtype='<c16')
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError('nonfinite or nonmatrix physics response')
    out.write(f'{a.shape[0]} {a.shape[1]}\n'.encode())
    out.write(a.tobytes(order='F'))


def receive(inp, rows, cols):
    dims = tuple(map(int, inp.readline().split()))
    if dims != (rows, cols):
        raise ValueError(f'expected {(rows, cols)}, got {dims}')
    a = np.frombuffer(inp.read(rows * cols * 16), dtype='<c16').reshape(dims, order='F')
    if not np.isfinite(a).all():
        raise ValueError('nonfinite physics request')
    return a


def serve(root, run, grid, parity, es, inp, out):
    if sys.flags.optimize or np.finfo(np.longdouble).nmant <= 52:
        raise RuntimeError('run without -O and with extended-precision geometry (x86 on macOS)')
    if (np.__version__, scipy.__version__) != ('2.3.5', '1.17.0'):
        raise RuntimeError('install the versions pinned in the P2 release')
    if any(os.environ.get(k) != '1' for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                                               'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS')):
        raise RuntimeError('require one CPU thread per numerical backend')
    run = run.resolve()
    work = run / 'blocks-source'
    bases = stage(root, work)
    sys.path.insert(0, str(work / 'research_v4/coupled'))
    from global_model import maxwell_maps, poisson_maps
    m = model(grid, parity, es)
    meta = dict(m.metadata(), release_manifest_sha256=MANIFEST, basis_file=BASIS,
                basis_sha256=manifest(root)[BASIS], platform=platform.machine(),
                longdouble_significand_bits=np.finfo(np.longdouble).nmant + 1,
                numpy=np.__version__, scipy=scipy.__version__)
    (run / 'model.json').write_text(json.dumps(meta, indent=2, allow_nan=False))
    for u in bases:
        send(out, u)
    out.flush()
    z = None
    for line in inp:
        cmd, *args = line.decode().split()
        if cmd == 'end' and not args:
            return
        if cmd in ('blocks', 'neutral'):
            re, im = map(float, args)
            probe = complex(re, im)
            if not np.isfinite(probe) or re <= 0:
                raise ValueError('the retarded physical exterior requires Re(lambda)>0')
            if cmd == 'neutral':
                for face in ('left', 'right'):
                    send(out, m.exterior.scattering(probe, face, True)['reflection'])
            else:
                z = probe
                vac = (poisson_maps if es else maxwell_maps).maps(m.p, z)
                q, t, drive = m.passing.trace_maps(z)
                for a in (vac['G'], vac['H'], vac['cold_current'], q, t, drive):
                    send(out, a)
                for face in ('left', 'right'):
                    sc = m.exterior.scattering(z, face)
                    nf, nh = m.field_channels, m.homogeneous_size
                    for a in (vac['faces'][face]['G'], vac['faces'][face]['H'],
                              sc['maps']['incoming'][:nf, :nh], sc['maps']['outgoing'][:nf, :nh],
                              sc['reflection']):
                        send(out, a)
        elif cmd == 'weights' and not args:
            for face in ('left', 'right'):
                maps = m.exterior.characteristic_maps(face, True)
                for key in ('incoming', 'outgoing'):
                    send(out, np.linalg.norm(maps[key], axis=1))
        elif cmd in ('dense', 'current', 'components') and z is not None and not args:
            dense = cmd == 'dense'
            field = receive(inp, 5*m.size, m.operator_size if dense else 1)
            if not dense:
                field = field[:, 0]
            # Dense and compiled-action contractions are independent upstream kernels.
            if dense:
                total = (m.trapped.kinetic(z) + m.passing.kinetic(z)) @ field
                total += m.cold.action(z, field)
                send(out, total)
            else:
                trapped = m.trapped.action(z, field)
                passed = m.passing.action(z, field)
                cold = m.cold.action(z, field)
                if cmd == 'components':
                    ambient = m.trapped.action(z, field, core_only=True)
                    for a in (ambient, trapped-ambient, passed, cold):
                        send(out, a)
                else:
                    send(out, trapped + passed + cold)
        else:
            raise ValueError(f'invalid command {cmd}')
        out.flush()
    raise EOFError('client disappeared before clean shutdown')


if __name__ == '__main__':
    root, run, grid, parity, kind = sys.argv[1:]
    if kind not in ('es', 'em') or int(parity) not in (-1, 1):
        raise ValueError('expected es/em and parity +/-1')
    with redirect_stdout(sys.stderr):
        serve(Path(root), Path(run), grid, int(parity), kind == 'es',
              sys.stdin.buffer, sys.__stdout__.buffer)
