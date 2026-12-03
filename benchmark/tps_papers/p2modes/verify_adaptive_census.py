"""Independently certify ONLY the physical, calibrated, level-0-seeded adaptive experiment.

There is intentionally no --partial or dyadic compatibility path. No reference
curve is read until the complete native binary inventory has passed independent
replay, including every hazard, mandatory sample and stopping decision.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys
from adaptive_replay import Q, replay_adaptive
from census_replay import ABS, RAT, MODELS, BOUNDS, need
from verify_full_census import (MANIFEST, Release, cross_native_pairs, cross_poles,
                                cross_samples, publish_new, release_curves)


def verify(root,experiment,uniform,witness=None,native_modes=None):
    points,native=replay_adaptive(experiment,uniform,witness)
    # Preserve exact non-dyadic addresses in the old helper's common-coordinate
    # ledger (96,480,576 are the three non-origin corner addresses).
    addresses={Fraction(16*t,Q):p for t,p in points.items()}; rel=Release(root)
    tables,reference=release_curves(rel); shared=cross_samples(addresses,tables,True)
    n=native['rounds'][-1]['integer']; need(n==reference,'native adaptive counts disagree with independently unwound reference contours')
    poles=cross_poles(rel); need(all(n[k]==v for k,v in poles['counts'].items()),'wrong count of distinct physical roots in parity sector')
    out=dict(schema='p2modes.calibrated-baselevel-census.v1',complete=True,
             status='verified_separate_adaptive_physical_count',native_method='native_level0_global_then_adaptive_trisection',
             certifies_dyadic_census=False,bounds=list(BOUNDS),convention='CCW in gamma+i*omega; no repeated corner',
             resolution='24 cells; DG degree 5; cold_nx=32',windings={k:n[k] for k in ABS+RAT},
             physical_counts={m:n[m+':-1']+n[m+':1'] for m in MODELS},native=native,
             archive_shared_samples=shared,archive_pole_crosscheck=poles,archive_manifest_sha256=MANIFEST)
    if native_modes is not None: out['fresh_tracked_coarse_subset']=cross_native_pairs(rel,native_modes,poles)
    out['reference_sha256']=rel.files
    return out


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('experiment',type=Path)
    p.add_argument('--uniform-source',required=True,type=Path,help='original producer level and its 60 immutable node files (read only)')
    p.add_argument('--source-witness',type=Path,help='original first-level digest witness if relocated separately from uniform source')
    p.add_argument('--native-modes',type=Path);p.add_argument('--output',type=Path,help='new certificate path, outside all inputs')
    a=p.parse_args(argv)
    try:
        if a.output:
            paths=[a.archive,a.experiment,a.uniform_source]+([a.native_modes] if a.native_modes else [])
            need(all(not a.output.resolve().is_relative_to(d.resolve()) for d in paths) and
                 (a.source_witness is None or a.source_witness.resolve()!=a.output.resolve()), 'publication inside input')
        data=(json.dumps(verify(a.archive,a.experiment,a.uniform_source,a.source_witness,a.native_modes),allow_nan=False,indent=2,sort_keys=True)+'\n').encode()
        if a.output: publish_new(a.output,data)
        else: sys.stdout.buffer.write(data)
        return 0
    except (OSError,ValueError,KeyError,IndexError,TypeError,OverflowError) as err:
        print('REFUSED independent adaptive physical census:',err,file=sys.stderr);return 1


if __name__=='__main__': raise SystemExit(main())
