"""Exercise the public prefix and work-matrix checks on tiny copies, without evolving a wave."""
import argparse
import csv
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from verify_matrix import verify_matrix
from verify_prefix import verify_prefix


def check(p3, prefix, table):
    verify_prefix(p3, prefix)
    verify_matrix(p3, table)
    t = TestCase()
    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        for name in ('field.bin', 'history.tsv', 'run.toml', 'status.toml'):
            shutil.copy(prefix / name, d / name)
        field = np.fromfile(d / 'field.bin', dtype=complex)
        field[-1] = np.nan + 1j
        field.tofile(d / 'field.bin')
        with t.assertRaisesRegex(ValueError, 'nonfinite prefix field'):
            verify_prefix(p3, d)

        for case, message in [('half_amplitude', 'incorrect corner work'),
                              ('positive_reset', 'sub-floor reset corner')]:
            with table.open() as f:
                rows = list(csv.DictReader(f, delimiter='\t'))
            row = next(r for r in rows if r['case'] == case)
            row['corner_work'] = '1.0'
            if case != 'positive_reset':
                row['post_corner_work_fraction'] = str(1 - 1 / float(row['work']))
            with (d / 'bad.tsv').open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=row, delimiter='\t')
                writer.writeheader()
                writer.writerows(rows)
            with t.assertRaisesRegex(ValueError, message):
                verify_matrix(p3, d / 'bad.tsv')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('p3', 'prefix', 'table'):
        ap.add_argument(key, type=Path)
    check(**vars(ap.parse_args()))
    print('Accepted complete controls; rejected nonfinite harmonic, false corner partition and supra-floor reset corner.')
