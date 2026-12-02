"""Fresh independent half-Gaussian Schur scattering comparisons, including all particle blocks."""
import argparse
import hashlib
from pathlib import Path
import sys
import numpy as np


def verify(root, data):
    sys.dont_write_bytecode=True
    src=root/'research_v4/exterior'
    for entry in Path(__file__).with_name('orbit_sources.sha256').read_text().splitlines():
        digest, rel=entry.split()
        if Path(rel).name in ('half_range.py','hermite_poisson.py','hermite_maxwell.py'):
            if hashlib.sha256((root/rel).read_bytes()).hexdigest()!=digest:
                raise ValueError(f'unrecognized {rel}')
    sys.path.insert(0,str(src))
    from half_range import HalfRangeMaxwellExterior,HalfRangePoissonExterior,ExteriorParameters
    for name,cls,nf in [('maxwell',HalfRangeMaxwellExterior,2),('poisson',HalfRangePoissonExterior,1)]:
        for nx in (24,32):
            ex=cls(ExteriorParameters(nx=nx,perpendicular_degree=2,density=.002,thermal=1/52,omega_c=1.5,ky=.35))
            label=f'{name}_N{nx}'; shape=nf+3*nx
            rule=np.fromfile(data/(label+'_rule.f64'),dtype='<f8').reshape((nx,2),order='F')
            np.testing.assert_allclose(rule,np.stack([ex.velocity_nodes,ex.gauss_weights],axis=1),atol=5e-13,rtol=1e-11)
            for i,s in enumerate((.031+.807j,.047+.936j),1):
                for face in ('left','right'):
                    r=ex.scattering(s,face)['reflection']
                    j=np.fromfile(data/f'{label}_{i}_{face}.c128',dtype='<c16').reshape((shape,shape),order='F')
                    if not np.isfinite(j).all() or not np.isfinite(r).all():
                        raise ValueError('non-finite scattering data')
                    # Check all four blocks, not just the (large) kf contribution to ||R||.
                    errors=[]
                    for u in (slice(nf),slice(nf,None)):
                        for v in (slice(nf),slice(nf,None)):
                            errors.append(np.linalg.norm(r[u,v]-j[u,v])/np.linalg.norm(r[u,v]))
                            if not np.isfinite(errors[-1]) or errors[-1]>2e-8:
                                raise ValueError(f'{label} {face}: unresolved individual scattering block')
                            np.testing.assert_allclose(j[u,v],r[u,v],atol=5e-11,rtol=5e-9)
                    print(f'{label} {s} {face}: relative ff,fk,kf,kk = {errors}',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('paper_root',type=Path); ap.add_argument('native_dir',type=Path)
    a=ap.parse_args(); verify(a.paper_root.resolve(),a.native_dir)
