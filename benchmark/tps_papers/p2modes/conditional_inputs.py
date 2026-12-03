"""Decode *verification only* data. Never imported by a mode generator.

There are no poles/fields/matrices from modal solves in these inputs. The
trajectories and contour samples themselves are archived, not newly evolved
or evaluated. Their complete file hashes are bound to the released catalog.
"""
import io
import json
from pathlib import Path
import sys
import numpy as np
from live_blocks import manifest, checked, send


def prepare(root, outdir):
    if outdir.resolve().is_relative_to(root.resolve()):
        raise ValueError('output cannot be inside the archive')
    outdir.mkdir(parents=False, exist_ok=False)
    cat = manifest(root)
    used = {}
    def read(name):
        used[name] = cat[name]
        return checked(root / name, cat[name])
    for sector, tag, stop in [(-1,'MINUS',600),(1,'PLUS',600),(0,'ZERO_BEAM',500)]:
        base = 'research_v4/stationary/DILUTE_A010_IVP_'+tag+'_M7_K5_DT050'
        j = json.loads(read(base+'.json')); meta = j['metadata']
        if (j['complete'], meta['degree'], meta['source_n'], meta['parity'], meta['dt'],
            meta['field_history_scope'], j['time'][-1]) != (True,7,24,sector,.5,'source',stop):
            raise ValueError('incorrect completed pulse history')
        with np.load(io.BytesIO(read(base+'_fields.npz')), allow_pickle=False) as src:
            # Only raw full six-field history and timestamp grid; no DMD outputs.
            times = src['time']; data = src['field']
            if not np.array_equal(times, np.arange(stop+1)) or data.shape != (stop+1,1152):
                raise ValueError('incomplete field histories or times')
            with (outdir/f'pulse_{sector}.bin').open('xb') as f:
                send(f, data.T)
    for case, path in [
            ('em','coupled/dilute8p6_A010_EM_BOUNDED_CERTIFIED_COUNT'),
            ('es','coupled/dilute8p6_A010_ES_BOUNDED_COUNT'),
            ('ratio','exterior/DILUTE8P6_A010_COMMON_NETWORK_RATIO_COUNT')]:
        a = json.loads(read('research_v4/'+path+'.json'))
        if a['complete'] is not True or a['bounds'] != [.024,.075,.8,1.05]:
            raise ValueError('incomplete or wrong spectral rectangle')
        rows = {tuple(v['lambda']):v for v in a['points'].values()}
        points = [tuple(x) for x in a['accepted_contour_nodes']]
        if len(points) != len(set(points)) or len(points)<4:
            raise ValueError('missing or duplicated contour samples')
        phases = []
        for z in points:
            v=rows[z]
            if case == 'ratio':
                p=[]
                for tag, delay in [('tau0',0.),('tau178',1.78)]:
                    nw=v['networks'][tag]
                    if nw['reflection_X'] != -.9 or nw['return_delay'] != delay:
                        raise ValueError('wrong spectral control')
                    p.append(nw['boundary_logdet'][0]-v['physical_boundary_logdet'][0])
                    p.extend(nw['sectors'][s]['logdet_ratio'][0] for s in ('-1','1'))
            else:
                p=[v['boundary_logdet'][0], *(v['sectors'][s]['logdet'][0] for s in ('-1','1'))]
            phases.append([complex(*z), *np.exp(1j*np.asarray(p))])
        with (outdir/(case+'_phases.bin')).open('xb') as f:
            send(f,np.asarray(phases).T)
    (outdir/'input_sha256.json').write_text(json.dumps(used,indent=2)+'\n')


if __name__ == '__main__':
    if len(sys.argv)!=3:
        raise SystemExit('usage: conditional_inputs.py ARCHIVE NEW_CONDITIONAL_DIR')
    prepare(*map(Path,sys.argv[1:]))
