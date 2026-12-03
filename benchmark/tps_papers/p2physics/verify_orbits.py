"""Independent physical probes: rebuild original production models and operate at off-pole λ.
Does not read the geometry bridge or use a saved susceptibility in either direction.
"""
import argparse
from pathlib import Path
import numpy as np
from probe_io import read_probe
from orbit_setup import GRIDS, production_setup


def verify(root,data,grid,amp):
    with production_setup(root,grid,amp) as (tr,pa):
        m=tr.size
        def check(name,expected,ext='c128'):
            shape=expected.shape; a=read_probe(data/(name+'.'+ext),'<c16' if ext=='c128' else '<f8',shape)
            if not np.isfinite(a).all() or not np.isfinite(expected).all():
                raise ValueError('nonfinite verification array: '+name)
            scale=np.linalg.norm(expected); err=np.linalg.norm(a-expected)/max(scale,np.finfo(float).tiny)
            print(f'{name} relative L2={err:.8e}, max absolute={np.max(abs(a-expected)):.8e}',flush=True)
            if err>3e-8:
                raise ValueError(f'large disagreement {name}: {err}')
            return a
        i=np.arange(1,5*m+1)[:,None]; j=np.arange(1,3)
        field=check('field',np.sin(i*(.013*j))+1j*np.cos(i*(.021*j)))
        # Original independent static mass integration re-traces the energy nodes.
        check('density_trapped',tr.static_density(),'f64')
        for j,s in enumerate((.031+.807j,.047+.936j),1):
            # Independent *dense* orbit moments and physical electric/magnetic contractions
            # at the first off-pole frequency. Compiled direct action at the second.
            trapped=tr.kinetic(s)@field if j==1 else tr.action(s,field)
            passing=pa.kinetic(s)@field if j==1 else pa.action(s,field)
            plateau=tr.action(s,field,core_only=True)
            for name,a in [('trapped',trapped),('passing',passing),('plateau',plateau),('beam',trapped-plateau)]:
                check(f'{name}_{j}',a)
            for name,a in zip(('Q','T','H'),pa.trace_maps(s)):
                check(f'{name}_{j}',a)
            # Magnetic driving of an isotropic passing Maxwellian vanishes exactly.
            zero=field.copy(); zero[:3*m]=0.
            if np.linalg.norm(pa.action(s,zero))!=0.:
                raise ValueError('passing magnetic-only response differs from zero')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('paper_root',type=Path)
    ap.add_argument('native_dir',type=Path); ap.add_argument('--grid',choices=GRIDS,required=True)
    ap.add_argument('--amplitude',type=float,default=.1); a=ap.parse_args()
    verify(a.paper_root.resolve(),a.native_dir,a.grid,a.amplitude)
