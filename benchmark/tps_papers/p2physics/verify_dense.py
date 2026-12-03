"""Compare all 15 DG current/field blocks (not just two probes), without modes or interpolation."""
import argparse
from pathlib import Path
import numpy as np
from probe_io import read_probe
from orbit_setup import GRIDS, production_setup


def verify(root,data,grid):
    with production_setup(root,grid) as (tr,pa):
        m=tr.size
        for name,model in [('trapped',tr),('passing',pa)]:
            a=read_probe(data/(name+'.c128'),'<c16',(3*m,5*m))
            b=model.kinetic(.031+.807j)
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError(f'nonfinite {name} matrix')
            for j in range(5):
                for k in range(3):
                    sl=np.s_[k*m:(k+1)*m,j*m:(j+1)*m]; norm=np.linalg.norm(b[sl]); diff=np.linalg.norm(a[sl]-b[sl]);
                    print(f'{name} J{k+1}<-F{j+1} |ref|={norm:.8g} |diff|={diff:.8g}',flush=True)
                    if norm==0 and np.any(a[sl]!=0):
                        raise ValueError(f'{name} acquired a drive absent from the physical component')
                    if not np.isfinite([norm,diff]).all() or diff>3e-9*norm+2e-12:
                        raise ValueError(f'full Galerkin matrix disagreement {name} block {k},{j}')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('paper_root',type=Path)
    ap.add_argument('native_dir',type=Path); ap.add_argument('--grid',choices=GRIDS,required=True)
    a=ap.parse_args(); verify(a.paper_root.resolve(),a.native_dir,a.grid)
