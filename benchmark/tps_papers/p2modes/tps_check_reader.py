"""Exercise real-array acceptance/failure paths on a copy of one completed case."""
from pathlib import Path
import argparse
import re
import shutil
import tempfile
import numpy as np
from verify import check_mode, manifest


def run(root, folder, grid, parity, kind, label):
    cat = manifest(root)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copytree(folder / label, tmp / label)
        def check():
            return check_mode(root, cat, tmp, grid, parity, kind, label)
        result = check()
        print('checked fresh physical arrays:', result['coefficients'])
        def rejected(description):
            try:
                check()
            except (ValueError, FileNotFoundError):
                print('correctly rejected:', description)
            else:
                raise AssertionError('invalid comparison accepted: ' + description)
        field = tmp / label / 'field.bin'
        data = field.read_bytes()
        field.unlink()
        rejected('missing field')
        field.write_bytes(data + b'\0' * 16)
        rejected('overlong field')
        header, raw = data.split(b'\n',1)
        wrong = np.frombuffer(raw, dtype='<c16').copy()
        wrong[0] = np.nan
        field.write_bytes(header+b'\n'+wrong.tobytes())
        rejected('nonfinite field')
        field.write_bytes(data)
        trace = tmp / label / 'outgoing.bin'
        header, raw = trace.read_bytes().split(b'\n',1)
        # Norms alone would accept this sign error.
        trace.write_bytes(header+b'\n'+(-np.frombuffer(raw,'<c16')).tobytes())
        rejected('trace in the wrong gauge')
        trace.write_bytes(header+b'\n'+raw)
        if kind=='em':
            # Preserve flux+particle-medium closure artificially by adding the
            # same offset on both sides. Raw half-range flux must still reject.
            meta=tmp/label/'mode.toml'; saved=meta.read_text()
            corrupted = re.sub(r'(?m)^((?:source|medium)_particle = )([^\n]+)$',
                               lambda m:m[1]+str(float(m[2])+1e-7), saved)
            if corrupted==saved:
                raise AssertionError('no half-range powers mutated')
            meta.write_text(corrupted)
            rejected('correlated source/medium particle budget error')
            meta.write_text(saved)



if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('cell', type=Path)
    p.add_argument('grid', choices=('coarse','fine'))
    p.add_argument('parity', type=int, choices=(-1,1))
    p.add_argument('kind', choices=('em','es'))
    p.add_argument('label', choices=('open','mirror','delayed'))
    a=p.parse_args()
    run(a.archive,a.cell,a.grid,a.parity,a.kind,a.label)
