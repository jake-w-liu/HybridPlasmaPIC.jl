"""Decode only the 2x2 physical control bases. No modal vectors or poles."""
from pathlib import Path
import io
import sys
import numpy as np
from live_blocks import BASIS, MANIFEST, checked, manifest


def extract(root, dest):
    if dest.resolve().is_relative_to(root.resolve()):
        raise ValueError('never write into the paper archive')
    catalog = manifest(root)
    with np.load(io.BytesIO(checked(root / BASIS, catalog[BASIS])), allow_pickle=False) as data:
        u = np.stack([data[face + '_polarization'] for face in ('left', 'right')])
    if u.shape != (2,2,2) or any(np.linalg.norm(b.conj().T @ b - np.eye(2)) > 1e-10 for b in u):
        raise ValueError('invalid physical network input')
    with dest.open('xb') as out:
        out.write((MANIFEST+' '+catalog[BASIS]+'\n').encode())
        for b in u:
            out.write(np.asarray(b,dtype='<c16').tobytes(order='F'))


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('usage: network_input.py ARCHIVE NEW_FILE')
    extract(*map(Path, sys.argv[1:]))
