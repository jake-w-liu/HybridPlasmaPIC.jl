"""Independent lab-velocity (not orbit-time) audit of every static modality/population."""
import argparse
import hashlib
from pathlib import Path
import sys
import numpy as np
from probe_io import read_probe
from numpy.polynomial.legendre import leggauss, legvander
from scipy.special import erfcx
from orbit_setup import GRIDS
from verify_cold import SOURCES, equilibrium


def verify(root, data, grid):
    sys.dont_write_bytecode=True
    for name,digest in SOURCES.items():
        if name.startswith('stationary/'):
            continue
        src=root / 'research_v4' / name
        if hashlib.sha256(src.read_bytes()).hexdigest()!=digest:
            raise ValueError(f'unrecognized numerical source: {name}')
        sys.path.insert(0,str(src.parent))
    eq=equilibrium()
    n,p,*_=GRIDS[grid]; m=n*(p+1); dx=32/n
    pops=('beam','plateau','passing','trapped')
    rho={pop:read_probe(data/f'density_{pop}.f64','<f8',(m,)) for pop in pops}
    for name,values in rho.items():
        if not np.isfinite(values).all() or values[::p+1].sum()<=0:
            raise ValueError(f'bad represented density {name}')
    np.testing.assert_allclose(rho['trapped'],rho['beam']+rho['plateau'],rtol=2e-11,atol=2e-14)
    def projected(order):
        z,w=leggauss(order); V=legvander(z,p)*np.sqrt((2*np.arange(p+1)+1)/dx)
        x=-16.+(np.arange(n)[:,None]+.5+z/2)*dx; phi=eq.potential(x)[0]
        beam=np.array([eq.moments(float(v),component='beam')[0] for v in phi.flat]).reshape(x.shape)
        ambient=np.array([eq.moments(float(v),component='ambient')[0] for v in phi.flat]).reshape(x.shape)
        # Passing Maxwellian tail: n_inf exp(Φ) erfc(√Φ), without overflow.
        passing=eq.p.ambient_density*erfcx(np.sqrt(phi)); plateau=ambient-passing
        return {key:((val*(w*dx/2))@V).ravel() for key,val in zip(pops,(beam,plateau,passing,beam+plateau))}
    b=projected(48); f=projected(80)
    for pop in pops:
        scale=np.linalg.norm(f[pop]); ref=np.linalg.norm(f[pop]-b[pop])/scale; err=np.linalg.norm(rho[pop]-f[pop])/scale
        print(f'{grid} {pop}: continuum projection control {ref:.8g}, orbit-density departure {err:.8g}',flush=True)
        if not np.isfinite([scale,ref,err]).all() or scale<=0 or ref>0.001 or err>0.01:
            raise ValueError(f'{pop}: continuum density not verified to 1%, or reference not resolved to 0.1%')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('paper_root',type=Path); p.add_argument('native_dir',type=Path)
    p.add_argument('--grid',choices=GRIDS,required=True); a=p.parse_args(); verify(a.paper_root.resolve(),a.native_dir,a.grid)
