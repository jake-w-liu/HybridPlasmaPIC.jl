"""Frequency-independent source setup. Copy only the pinned import closure to scratch:
upstream Python builds shared libraries beside its source when imported.
"""
from contextlib import contextmanager
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np
from verify_cold import equilibrium

# Table I and the documented coarse/reference grids; projection order, then
# energy order and maximum panel width, orbit degree, number of half-range nodes.
GRIDS = {'coarse': (24,5,10,5.,5,24), 'reference': (32,7,12,3.,7,24)}


@contextmanager
def production_setup(root, grid, amplitude=.1):
    if np.finfo(np.longdouble).eps >= np.finfo(float).eps:
        raise RuntimeError('the compensated trapped-energy geometry requires extended np.longdouble')
    n,p,e,width,od,nx=GRIDS[grid]
    with TemporaryDirectory() as tmp:
        work=Path(tmp)
        manifest=Path(__file__).with_name('orbit_sources.sha256')
        for line in manifest.read_text().splitlines():
            digest,rel=line.split()
            src=(root/rel).read_bytes()
            if hashlib.sha256(src).hexdigest()!=digest:
                raise ValueError(f'unrecognized source: {rel}')
            dest=work/rel; dest.parent.mkdir(parents=True,exist_ok=True); dest.write_bytes(src)
        for folder in ('coupled','physics','exterior'):
            sys.path.insert(0,str(work/'research_v4'/folder))
        from orbit_populations import TrappedPopulations,source_parameters
        from half_range import HalfRangeMaxwellExterior,ExteriorParameters
        from passing_response import PassingResponse
        eq=equilibrium(amplitude)
        audit=eq.audit_ion_density(length=32.)
        if not audit['positive'] or audit['minimum_potential']<0 or audit['face_potential']>1e-10:
            raise ValueError('invalid Poisson-compatible open source')
        gp=source_parameters(eq,n=n,degree=p,length=32.,ky=.35,omega_c=1.5,
                             energy_order=e,subcells=2,orbit_degree=od,geometry_order=32)
        trapped=TrappedPopulations(eq,gp,perpendicular_degree=2,max_energy_panel_width=width,
                                   verbose=False,retain_orbit_dense=False)
        ext=HalfRangeMaxwellExterior(ExteriorParameters(nx=nx,perpendicular_degree=2,
            density=.002,thermal=gp.thermal,omega_c=gp.omega_c,ky=gp.ky))
        passing=PassingResponse(trapped,ext,retain_orbit_dense=False)
        yield trapped,passing
