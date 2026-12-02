"""Compare independent native contour samples; partial points are not a count."""
from pathlib import Path
import argparse
import json
import tomllib
import numpy as np
from live_blocks import checked, manifest


def comparisons(root):
    catalog = manifest(root)
    def rows(name):
        key = 'research_v4/'+name+'.json'
        ref = json.loads(checked(root/key, catalog[key]))
        if ref['complete'] is not True:
            raise ValueError('uncertified reference')
        return ref['points'].values()
    physical = {'em': rows('coupled/dilute8p6_A010_EM_BOUNDED_CERTIFIED_COUNT'),
                'es': rows('coupled/dilute8p6_A010_ES_BOUNDED_COUNT')}
    networks = rows('exterior/DILUTE8P6_A010_COMMON_NETWORK_RATIO_COUNT')
    def compare_one(native, require_all):
        z = native['lambda']
        if np.shape(z)!=(2,) or not np.all(np.isfinite(z)):
            raise ValueError('invalid contour point')
        errors = {}
        for name, rs in [*physical.items(), ('mirror',networks),('delayed',networks)]:
            at = [r for r in rs if np.max(np.abs(np.subtract(r['lambda'],z)))<5e-14]
            if not at:
                if require_all:
                    raise ValueError('unmatched corner')
                continue
            r, = at
            if name in ('mirror','delayed'):
                r = r['networks']['tau0' if name=='mirror' else 'tau178']
            for sec in ('boundary','-1','1'):
                before = r['boundary_logdet'] if sec=='boundary' else r['sectors'][sec][
                    'logdet' if name in physical else 'controlled_logdet']
                after = native['determinants'][name][sec]
                phase = abs(np.angle(np.exp(1j*(before[0]-after['phase']))))
                logabs = abs(before[1]-after['logabs'])
                if not np.isfinite([phase,logabs]).all() or max(phase,logabs)>1e-8:
                    raise ValueError(f'contour mismatch {z} {name}:{sec}: {phase}, {logabs}')
                errors[name+':'+sec] = dict(phase=float(phase),logabs=float(logabs))
        return dict(point=z,errors=errors)
    return compare_one


def compare(root, folder, partial=False):
    check = comparisons(root)
    if not partial:
        native = tomllib.loads((folder/'corner.toml').read_text())
        return dict(scope='One fresh native physical contour point; not the full contour.',**check(native,True))
    nodes = list(folder.glob('node_*.toml'))
    if not nodes:
        raise ValueError('empty native contour')
    matched=[]
    for path in sorted(nodes,key=lambda p:int(p.stem.split('_')[-1])):
        r=check(tomllib.loads(path.read_text()),False)
        if r['errors']:
            matched.append(r)
    if not matched:
        raise ValueError('no common physical samples')
    values=[v for r in matched for v in r['errors'].values()]
    return dict(scope='Physical determinants at shared contour coordinates, not a spectrum count.',
                native_points=len(nodes), matched_points=len(matched), matched_determinants=len(values),
                max_phase_error=max(v['phase'] for v in values),max_logabs_error=max(v['logabs'] for v in values),
                points=matched)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path); p.add_argument('folder',type=Path)
    p.add_argument('--partial',action='store_true',help='compare the shared coordinates of a native sweep')
    a=p.parse_args(); print(json.dumps(compare(a.archive,a.folder,a.partial),indent=2,allow_nan=False))
