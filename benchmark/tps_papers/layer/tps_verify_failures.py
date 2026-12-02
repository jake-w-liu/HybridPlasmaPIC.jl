#!/usr/bin/env python3
"""Adversarial reader tests on scratch copies of real native outputs. Never edit evidence."""
import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from verify import (Audit, POLES, Reference, STEMS, check_mode, check_receipt, keyed_rows,
                    numeric, require)


def run(out, paper):
    # First require a complete, intact generation (verification itself is read-only).
    check_receipt(out)
    case = ('coarse', .3, 'correlated', 1)
    row = keyed_rows(out/'poles.csv',POLES,'campaign ell kind sign','campaign kind')[case]
    throws = TestCase().assertRaisesRegex
    ref = Reference(paper)
    with TemporaryDirectory(prefix='tps-layer-reader-') as tmp:
        scratch = Path(tmp)
        # Partial generated receipts and post-generation modification must fail.
        with throws(FileNotFoundError,'generated.sha256'):
            check_receipt(scratch)
        copy = scratch/'native'
        shutil.copytree(out,copy)
        with (copy/'fig6.csv').open('a') as f:
            f.write('\n')
        with throws(ValueError,'generated SHA-256 mismatch'):
            check_receipt(copy)
        (copy/'profile.csv').unlink()
        with throws(ValueError,'missing/unexpected generated files'):
            check_receipt(copy)
        # An unpinned reference or an altered file behind the correct manifest
        # must not become an oracle. Never modify the actual reference tree.
        mock = scratch/'paper'
        mock.mkdir()
        (mock/'MANIFEST.sha256').write_bytes(b'bad manifest\n')
        with throws(ValueError,'reference MANIFEST.sha256 does not match pin'):
            Reference(mock)
        shutil.copyfile(paper/'MANIFEST.sha256', mock/'MANIFEST.sha256')
        (mock/'results').mkdir()
        (mock/'results/main_results.json').write_bytes(b'{}')
        with throws(ValueError,'reference SHA-256 mismatch'):
            Reference(mock).raw('results/main_results.json')
        # Reject duplicate keys and nonfinite numeric cells independent of receipt.
        path = scratch/'bad.csv'
        for content, msg in [('sign,w\n1,0.3\n1,0.5\n','duplicate'),('sign,w\n1,nan\n','nonfinite')]:
            path.write_text(content)
            with throws(ValueError,msg):
                keyed_rows(path,'sign w','sign','')
        # Even a nominally "converged" off-pole frequency fails the recomputed
        # Poisson equation on the ORIGINAL Julia field. No field archive exists
        # for this coarse case; the check cannot use archived modes or poles.
        audit = Audit()
        check_mode({**row,'gamma':row['gamma']+.02},copy,ref,STEMS['coarse'],'wrong frequency',audit,numeric)
        require(any('direct_unscaled_Poisson' in e for e in audit.failures),'off-pole field accepted')
        # A coherent overall amplitude rescaling still solves the homogeneous
        # equation and reproduces phi,E from c, but cannot pass the border gauge.
        path = copy/'coarse/ell30/correlated_1.csv'
        with path.open() as f:
            header = f.readline().rstrip()
            vals = np.loadtxt(f,delimiter=',')
        vals[:,4:] *= 1.3
        np.savetxt(path,vals,delimiter=',',header=header,comments='')
        audit = Audit()
        check_mode(row,copy,ref,STEMS['coarse'],'wrong gauge',audit,numeric)
        require(any('normalization' in e for e in audit.failures),'wrong mode amplitude accepted')
        print('rejected missing receipt, missing array, changed hash, altered reference manifest/file, duplicate sign, nonfinite cell, off-pole field and wrong gauge')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output',type=Path)
    ap.add_argument('paper',type=Path)
    args = ap.parse_args()
    run(args.output,args.paper)
