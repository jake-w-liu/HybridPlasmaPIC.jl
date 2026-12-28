"""Reproduce the pressure gradient from nodal samples by solving for each cubic."""
from pathlib import Path
from hashlib import sha256
from statistics import median
import csv
import math
import numpy as np
import sys

def read(file):
    with file.open(encoding='utf-8') as source:
        return list(csv.DictReader(source,delimiter='\t'))

out = Path(sys.argv[1])
base = Path(sys.argv[2])
op = read(out/'opening.tsv')
samples = read(out/'samples.tsv')
timing = read(out/'timing.tsv')
wall = read(out/'wall.tsv')
assert len(samples)==2080 and len(op)==64 and len(wall)==8
# The four rows mean value at 0, value at 1, slope at 0, slope at 1.
M = np.array([[1.,0,0,0],[1.,1,1,1],[0,1.,0,0],[0,1.,2.,3.]])
A = np.linalg.inv(M)
def basis(x):
    return np.array([1, x, x**2, x**3]), np.array([0, 1., 2*x,3*x*x])

def check(d, p, seed):
    select = lambda row: row['d']==str(d) and row['p']==str(p) and row['seed']==str(seed)
    points = list(filter(select,samples))
    assert len(points)==130
    n1,n2 = int(80/d)+1,int(16/d)
    raw = np.fromfile(base/f'init{d}_{p}_{seed}.bin',dtype='<f8',count=n1*n2)
    signed = {row['n_sha256'] for row in filter(select,op)}
    assert {sha256(raw.tobytes()).hexdigest()}==signed
    n = raw.reshape((n1,n2),order='F')
    # Reference constant independent of the implementation.
    h = (5/8)*(np.cbrt(n)**2-1)
    hx = np.gradient(h,d,axis=0)
    k = 2*np.pi*np.fft.fftfreq(n2,d)
    k[n2//2] = 0
    hy = np.fft.ifft(1j*k*np.fft.fft(h,axis=1), axis=1).real
    hxy = np.gradient(hy,d,axis=0)
    errors = []
    for row in points:
        sx,sy = float(row['x'])/d, float(row['y'])/d
        i,j = math.floor(sx), math.floor(sy)
        corner = np.ix_([i,i+1],[j,(j+1)%n2])
        samples_h = np.block([[h[corner],d*hy[corner]], [d*hx[corner],d*d*hxy[corner]]])
        coef = A @ samples_h @ A.T
        x, xp = basis(sx-i)
        y, yp = basis(sy-j)
        ex = -(xp @ coef @ y) / d
        ey = -(x @ coef @ yp) / d
        errors.extend((abs(ex-float(row['ex'])),abs(ey-float(row['ey']))))
    assert max(errors) < 5e-13
    return max(errors)

print('NumPy',np.__version__,'max independent gradient discrepancy',
      max(check(d,p,s) for d in (.5,.25) for p in (64,20) for s in range(1,5)),
      '2080 particle positions, 16 pinned loads')
print('Opening diagnostics for each cell size and proton count')
print('dx ppc law mean_loop_rms max_any_loop rms_net_Fy rms_x_traction_defect mean_rmsx mean_rmsy rms_power_defect')
for d in (.5,.25):
    for p in (64,20):
        stats={}
        for law in ('pressure_gradient','enthalpy_gradient','hermite','Q1'):
            rows=[row for row in op if row['d']==str(d) and row['p']==str(p) and row['law']==law]
            assert len(rows)==4 and {int(r['seed']) for r in rows}==set(range(1,5))
            values = lambda key: np.array([float(row[key]) for row in rows])
            rms = lambda key: np.sqrt((values(key)**2).mean())
            # The spatial RMS is computed in Julia from particle charges.
            results=(values('loop_rms').mean(),values('loop_max').max(),rms('fy'),rms('fx_defect'),
                     values('rmsx').mean(),values('rmsy').mean(),rms('work_defect'))
            stats[law]=np.array(results)
            print(d,p,law,*[f'{x:.7g}' for x in results])
        ratios=stats['hermite']/stats['enthalpy_gradient']
        print('Hermite ratios to enthalpy CIC, RMS net Fy, axial noise, transverse noise',
              *[f'{ratios[i]:.6f}' for i in (2,4,5)])
print('Wall maximum hermite RMS / area',max(float(row['hermite_per_area']) for row in wall))
for label in ('enthalpy_gradient','hermite','single_species_setup'):
    small = [row for row in timing if row['policy']==label]
    print('Timing',label,'median_seconds',median(float(row['seconds']) for row in small),
          'median_bytes',median(int(row['bytes']) for row in small))
