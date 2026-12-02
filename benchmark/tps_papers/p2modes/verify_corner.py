"""Compare an independently built native contour point, not a native pole count."""
from pathlib import Path
import json
import sys
import tomllib
import numpy as np
from live_blocks import checked, manifest


def compare(root, pilot):
    catalog = manifest(root)
    native = tomllib.loads((pilot/'corner.toml').read_text())
    z = native['lambda']
    def row(name):
        key = 'research_v4/'+name+'.json'
        ref = json.loads(checked(root/key, catalog[key]))
        if ref['complete'] is not True:
            raise ValueError('uncertified reference')
        r, = [r for r in ref['points'].values() if r['lambda'] == z]
        return r
    em = row('coupled/dilute8p6_A010_EM_BOUNDED_CERTIFIED_COUNT')
    es = row('coupled/dilute8p6_A010_ES_BOUNDED_COUNT')
    changed = row('exterior/DILUTE8P6_A010_COMMON_NETWORK_RATIO_COUNT')['networks']
    errors = {}
    for name, r in [('em',em),('es',es),('mirror',changed['tau0']),('delayed',changed['tau178'])]:
        for sec in ('boundary','-1','1'):
            before = r['boundary_logdet'] if sec=='boundary' else r['sectors'][sec][
                'logdet' if name in ('em','es') else 'controlled_logdet']
            after = native['determinants'][name][sec]
            phase = abs(np.angle(np.exp(1j*(before[0]-after['phase']))))
            logabs = abs(before[1]-after['logabs'])
            if not np.isfinite([phase,logabs]).all() or max(phase,logabs)>1e-8:
                raise ValueError(f'corner mismatch {name}:{sec}: {phase}, {logabs}')
            errors[name+':'+sec] = dict(phase=float(phase), logabs=float(logabs))
    return dict(scope='One fresh native physical contour point; not the full contour.',
                point=z, errors=errors)


if __name__ == '__main__':
    if len(sys.argv)!=3:
        raise SystemExit('usage: verify_corner.py P2_ARCHIVE COMPLETED_CORNER_DIRECTORY')
    print(json.dumps(compare(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
