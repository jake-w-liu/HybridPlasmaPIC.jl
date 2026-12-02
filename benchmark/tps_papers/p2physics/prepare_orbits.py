"""Export only fresh orbit-time geometry, never frequency-dependent matrices or modes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import tempfile
import numpy as np
from orbit_setup import GRIDS, production_setup


def write_orbit(io,orb,ds):
    # Each oriented segment is supported in at most one DG cell. Unpack its two
    # real, local Legendre observation maps without forming a global dense basis.
    idx=orb.indices
    q,dt,width=orb.values.shape
    if np.any(orb.values.imag) or np.any(np.asarray(orb.widths).imag):
        raise ValueError('complex geometry cannot represent these real particle characteristics')
    coef=np.zeros((2,q,ds,dt),dtype='<f8'); cell=np.full(q,-1,dtype='<i4')
    for k in range(width):
        mask=idx[:,k]>=0
        for v in (0,1):
            qq=np.flatnonzero(mask & (idx[:,k]//orb.m==v))
            cols=orb.columns[idx[qq,k]%orb.m]
            ic=cols//ds
            if np.any((cell[qq]!=-1)&(cell[qq]!=ic)):
                raise ValueError('orbit-time segment spans field cells')
            cell[qq]=ic; coef[v,qq,cols%ds,:]=orb.values[qq,:,k].real
    # Zero for no support, otherwise 1-based DG cell in the Julia ABI.
    io.write(struct.pack('<iddi',int(orb.periodic),orb.h,orb.weight,q))
    np.asarray(orb.widths.real,dtype='<f8').tofile(io); (cell+1).tofile(io); coef.tofile(io)


def prepare(root,dest,grid,amp):
    if dest.exists() or dest.is_symlink():
        raise ValueError('new output directory required')
    if not math.isfinite(amp) or not 0<=amp<110.:
        raise ValueError('invalid corrugation amplitude')
    n,p,e,width,od,nx=GRIDS[grid]
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp, production_setup(root,grid,amp) as (tr,pa):
        out=Path(tmp); path=out/'geometry.bin'
        with path.open('wb') as io:
            io.write(b'TPSORB01'); io.write(struct.pack('<6id',n,p+1,od+1,len(tr.orbits),nx,2,amp))
            np.asarray(pa.velocity_nodes,dtype='<f8').tofile(io); np.asarray(pa.gauss_weights,dtype='<f8').tofile(io)
            for model in (tr,pa):
                for orb in model.orbits:
                    write_orbit(io,orb,p+1)
        with path.open('rb') as io:
            digest=hashlib.file_digest(io,'sha256').hexdigest()
        (out/'geometry.sha256').write_text(f'{digest}  geometry.bin\n')
        record=dict(grid=grid,n=n,space_degree=p,orbit_degree=od,energy_order=e,panel_width=width,
            geometry_order=32,subcells=2,exterior_nx=nx,perpendicular_degree=2,amplitude=amp,
            trapped_count=len(tr.orbits),passing_count=len(pa.orbits),minimum_margin=tr.minimum_interior_margin,
            sha256=digest,source_manifest_sha256=hashlib.sha256(Path(__file__).with_name('orbit_sources.sha256').read_bytes()).hexdigest())
        if not np.isfinite(record['minimum_margin']) or record['minimum_margin']<=0 or len(pa.orbits)!=nx:
            raise ValueError('incomplete geometry')
        (out/'geometry.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
        print(record,flush=True)
        out.rename(dest)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('paper_root',type=Path)
    ap.add_argument('output',type=Path); ap.add_argument('--grid',choices=GRIDS,required=True)
    ap.add_argument('--amplitude',type=float,default=.1); a=ap.parse_args()
    prepare(a.paper_root.resolve(),a.output.absolute(),a.grid,a.amplitude)
