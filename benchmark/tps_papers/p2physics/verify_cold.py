"""Read-only cross-implementation check using the actual production sparse DG solve."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys
import numpy as np
from probe_io import read_probe

SOURCES = {
    'physics/localized_trapped_equilibrium.py': '18cafd32ec000e1d3dc446710cff1356e9bb44d295665d32d811e100afc3d021',
    'coupled/potential_profile.py': '2f710580c3dab4e4f50927e18e4da0106b2081b3d35a938aaf55d1fab685b67e',
    'stationary/hermite_core.py': 'cd8d43a976fb14817b8450e9b904b9ea8e1ebca348c8a2e3622b63277c73ac38',
}


def equilibrium(amplitude=.1):
    from localized_trapped_equilibrium import EquilibriumParameters, LocalizedTrappedEquilibrium
    return LocalizedTrappedEquilibrium(EquilibriumParameters(
        ambient_density=.002, broad_width=8., broad_power=6, barrier_position=4.,
        barrier_width=2/3, corrugation_amplitude=amplitude, corrugation_width=16/3,
        corrugation_wavenumber=3.2))


def verify(root, data):
    sys.dont_write_bytecode = True
    for name, digest in SOURCES.items():
        path = root / 'research_v4' / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'unrecognized numerical source: {name}')
        sys.path.insert(0, str(path.parent))
    from hermite_core import CoreParameters, HermiteCore
    n, p, m = 32, 7, 32*8
    e = equilibrium()
    cfg = CoreParameters(n=n, degree=p, length=32., ky=.35, omega_c=1.5,
                         log_density_infinity=np.log(e.localized_cold_center_density)-110.)
    def read(name, rows):
        a = read_probe(data / (name+'.c128'), '<c16', (rows,2))
        if not np.isfinite(a).all():
            raise ValueError(f'nonfinite data: {name}')
        return a
    field = read('field',5*m)
    i=np.arange(1,5*m+1)[:,None]; j=np.arange(1,3)
    np.testing.assert_allclose(field, np.sin(i*(.013*j))+1j*np.cos(i*(.021*j)),rtol=2e-14,atol=2e-14)
    with (data / 'budgets.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    cases=[('reference_minus',.031+.807j,-1,48,2.),('reference_plus',.047+.936j,1,48,2.),
           ('refined_minus',.031+.807j,-1,64,2.),('undamped_minus',.031+.807j,-1,48,0.)]
    if len(rows)!=2*len(cases):
        raise ValueError('missing or duplicate budgets')
    for name,s,sector,nx,strength in cases:
        core=HermiteCore(cfg,nx=nx,perpendicular_degree=2,potential=lambda x:e.potential(x)[:2],
                        parity=sector,closure_strength=strength,closure_order=8,cache_frequencies=0,
                        factor_layout='cell',factor_ordering='MMD_AT_PLUS_A')
        ref, budget=core.action(s,field,diagnostics=True)
        native=read(name,3*m)
        relative=np.linalg.norm(native-ref)/np.linalg.norm(ref)
        print(f'{name} relative ||J-Jind||={relative:.9g}, max abs={np.max(abs(native-ref)):.9g}',flush=True)
        np.testing.assert_allclose(native,ref,rtol=5e-10,atol=2e-12)
        case=sorted((r for r in rows if r['case']==name),key=lambda r:int(r['column']))
        if [int(r['column']) for r in case]!=[1,2]:
            raise ValueError(f'incomplete budget {name}')
        for col,r in enumerate(case):
            if (complex(float(r['lambda_re']),float(r['lambda_im'])),int(r['sector']),int(r['nx']),float(r['absorber'])) != (s,sector,nx,strength):
                raise ValueError(f'wrong case metadata {name}')
            np.testing.assert_allclose([float(r[k]) for k in ('work','storage','upwind','closure','balance_error')],
                [budget['electric_work'][col],s.real*budget['state_norm_squared'][col],
                 budget['spatial_upwind_dissipation'][col],budget['hermite_absorption'][col],0.],atol=3e-10,rtol=2e-10)
    base=read('reference_minus',3*m)
    for control in ('refined_minus','undamped_minus'):
        print(f'{control} change vs reference in J: {np.linalg.norm(read(control,3*m)-base)/np.linalg.norm(base):.9g}')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('paper_root',type=Path); ap.add_argument('native_dir',type=Path)
    args=ap.parse_args(); verify(args.paper_root.resolve(),args.native_dir)
