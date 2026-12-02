"""Independently measure the on/off band comparison from generated snapshots.
Reject unmatched configurations, passive amplitudes, pulses or extraction provenance.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tomllib
import numpy as np


def read_run(src, extracted):
    m = tomllib.loads((src/'run.toml').read_text())
    x = tomllib.loads((extracted/'extraction.toml').read_text())
    data = (src/'fields.c128').read_bytes()
    if not m['complete'] or hashlib.sha256(data).hexdigest() != m['field_sha256'] or x['snapshot_sha256'] != m['field_sha256']:
        raise ValueError('incomplete or damaged time history / incorrect extraction')
    a = np.frombuffer(data,dtype='<c16').reshape(m['count'],6,m['n'],m['maxwell_degree']+1)
    if np.any(a[0,:5]) or not np.linalg.norm(a[0,5]) > 0: raise ValueError('invalid magnetic pulse')
    rows = list(csv.DictReader((extracted/'band.csv').open()))
    return m,a,rows


def measure(m,a,rows,p):
    n=m['n']; d=m['maxwell_degree']+1
    sign=np.array([-1,1,1,1,-1,-1])[None,:,None,None]*(-1.)**np.arange(d)[None,None,None,:]
    x=(a[:,:,:n//2]+p*sign*a[:,:,::-1][:,:,:n//2])/np.sqrt(2)
    b=np.linalg.norm(x[0,3:]); sample=m['snapshot_dt'];width=round(128/sample); width+=width%2
    t=np.arange(len(a))*sample; w=np.hanning(width);s=2/m['dt'];bounds=s*np.arctan(np.array([.8,1.05])/s)
    omega=2*np.pi*np.fft.fftfreq(width,d=sample);mask=(abs(omega)>=bounds[0]) & (abs(omega)<=bounds[1])
    times=[];amplitudes=[]
    for j in range(0,len(a)-width+1,round(20/sample)):
        X=x[j:j+width,:3].reshape(width,-1)*w[:,None]
        f=np.fft.fft(X,axis=0);amp=np.sqrt(np.sum(abs(f[mask])**2)/(width*np.sum(w**2)))/b
        times.append((t[j]+t[j+width-1])/2);amplitudes.append(amp)
    data=[r for r in rows if int(r['parity'])==p]
    np.testing.assert_array_equal(times,[float(r['center']) for r in data]); np.testing.assert_allclose(amplitudes,[float(r['normalized_band_amplitude']) for r in data],rtol=2e-12,atol=0)
    np.testing.assert_allclose(b,[float(r['initial_magnetic_norm']) for r in data],rtol=2e-13,atol=0)
    return np.array(times),np.array(amplitudes),b


def check(on,off,exon,exoff,output):
    a,X,ra=read_run(on,exon); b,Y,rb=read_run(off,exoff)
    keys='n degree maxwell_degree orbit_degree energy_order energy_panel_width orbit_subcells geometry_order exterior_nx cold_nx perpendicular_degree phase_subdivisions lead source_length ky omega_c thermal buffer ramp damping dt snapshot_dt core_density'.split()
    if any(a[k]!=b[k] for k in keys) or not (a['energetic'] and not b['energetic'] and a['beam_amplitude']>0==b['beam_amplitude']):raise ValueError('not a matched energetic-removal control')
    # The same analytic pulse must have produced bitwise-identical initial fields.
    np.testing.assert_array_equal(X[0],Y[0]);report={}
    for p in (-1,1):
        ta,xa,ba=measure(a,X,ra,p);tb,xb,bb=measure(b,Y,rb,p)
        t,ia,ib=np.intersect1d(ta,tb,return_indices=True); fits=[]
        for t0 in (200,250,300):
            mask=t>=t0
            if np.count_nonzero(mask)<4:continue
            da=np.polyfit(t[mask],np.log(xa[ia][mask]),1);db=np.polyfit(t[mask],np.log(xb[ib][mask]),1)
            fits.append(dict(start=t[mask][0],stop=t[-1],on_slope=da[0],off_slope=db[0]))
        report[str(p)]=dict(center=t.tolist(),on_amplitude=xa[ia].tolist(),off_amplitude=xb[ib].tolist(),
            pulse_norm=float(ba),last_center=float(t[-1]),last_ratio=float(xa[ia[-1]]/xb[ib[-1]]),fits=fits)
        print(p,report[str(p)]['last_center'],report[str(p)]['last_ratio'],fits,flush=True)
    with output.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':
    q=argparse.ArgumentParser();[q.add_argument(k,type=Path) for k in ('on','off','exon','exoff','output')]
    v=q.parse_args();check(v.on,v.off,v.exon,v.exoff,v.output)
