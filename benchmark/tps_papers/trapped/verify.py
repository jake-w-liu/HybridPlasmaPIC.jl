#!/usr/bin/env python3
"""Check the generated stationary source (Figure 1) against the frozen numerical archive."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def table(path, header, shape):
    with path.open() as stream:
        require(stream.readline().strip() == header, f"invalid columns: {path}")
        a = np.loadtxt(stream, delimiter=',')
    require(a.shape == shape and np.isfinite(a).all(), f"nonfinite or incomplete table: {path}")
    return a


def check_electric(phi, electric, dx):
    # Fourth-order on every row, including one-sided stencils at both faces.
    # Reflection alone cannot detect equal-and-opposite errors at the faces.
    dphi = np.empty_like(phi)
    dphi[2:-2] = phi[:-4] - 8*phi[1:-3] + 8*phi[3:-1] - phi[4:]
    edge = np.array([[-25,48,-36,16,-3], [-3,-10,18,-6,1]])
    dphi[:2] = edge @ phi[:5]
    dphi[-2:] = -(edge @ phi[:-6:-1])[::-1]
    error = float(np.max(np.abs(electric + dphi/(12*dx*52**2))))
    require(error < 1e-8 and np.max(np.abs(electric+electric[::-1]))<1e-13,
            'electric field disagrees with potential')
    return error


def verify(out, paper):
    b = (paper/'paper/figures/equilibrium_data.npz').read_bytes()
    digest = hashlib.sha256(b).hexdigest()
    require(digest == '04c79800ae0d8d3019e21a0aff36b291fafb83e10670236b140ffa7854e3ae95', 'wrong Fig. 1 reference')
    p = table(out/'density.csv','x,phi,electric,electron_density,ion_density',(801,5))
    beam = table(out/'beam.csv','x,vx,beam_parallel_distribution',(181*181,3)).reshape(181,181,3)
    with np.load(io.BytesIO(b), allow_pickle=False) as ref:
        x = p[:,0]
        check = {'x': x-ref['x'], 'phi': p[:,1]-ref['phi'], 'electron_density': p[:,3]-ref['electron_density'],
                 'ion_density': p[:,4]-ref['ion_density'], 'beam_x': beam[:,:,0]-ref['beam_x'][:,None],
                 'beam_v': beam[:,:,1]-ref['beam_v'][None,:], 'beam_parallel_distribution': beam[:,:,2]-ref['beam_parallel_distribution']}
    errors = {k: float(np.max(np.abs(v))) for k,v in check.items()}
    require(all(e < 5e-12 for e in errors.values()), f'Figure 1 differs from the archive: {errors}')
    require(np.all(p[:,3:5] > 0) and np.min(beam[:,:,2]) >= 0 and np.max(beam[:,:,2])>0, 'invalid source populations')
    # Electric field is extra (not archived); do not reuse the generator's derivative.
    error = check_electric(p[:,1], p[:,2], x[1]-x[0])
    return dict(maximum_absolute_errors=errors, minimum_sampled_ion_density=float(p[:,4].min()),
                independent_electric_field_fd_error=error, density_rows=len(p), beam_values=beam.shape[0]*beam.shape[1])


if __name__ == '__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('outputs',type=Path);a.add_argument('paper_root',type=Path)
    v=a.parse_args();print(json.dumps(verify(v.outputs,v.paper_root),indent=2,allow_nan=False))
