"""Independent sign and magnitude check on the 16 frozen density exports."""
from pathlib import Path
import numpy as np
import csv, sys, hashlib
root = Path(sys.argv[1])
rows=[]
for step in (0.5,0.25):
    nx,ny=round(80/step)+1,round(16/step)
    ky=2*np.pi*np.fft.rfftfreq(ny,d=step)
    ky[-1]=0
    for protons in (64,20):
        for seed in (1,2,3,4):
            name=f"init{step}_{protons}_{seed}.bin"
            data=(root / name).read_bytes()
            n,raw,_,_,_,projected,previous = np.frombuffer(data, dtype='<f8').reshape((7,ny,nx)).transpose(0,2,1)
            dx=lambda v:np.gradient(v, step, axis=0, edge_order=1)
            dy=lambda v:np.fft.irfft(np.fft.rfft(v,axis=1)*ky*1j, n=ny,axis=1)
            rms=lambda v: float(np.sqrt(np.mean(v[4:-4,:]**2)))
            p=n**(5/3)*0.25
            pressure_source=dx(dy(p)/n)-dy(dx(p)/n)
            h=(5/8)*(n**(2/3)-1)
            curl_h=dx(dy(h))-dy(dx(h))
            err = np.max(np.abs(pressure_source - raw))
            assert err < 1e-12 and rms(curl_h)<1e-12
            assert rms(raw-projected)<1e-12 and rms(raw)>0.01
            rows.append(dict(seed=seed, dx=step, protons=protons, rms_raw=rms(raw),
                rms_projected=rms(projected),rms_predicted=rms(pressure_source),
                peak_difference=float(err),rms_curlh=rms(curl_h), sha256=hashlib.sha256(data).hexdigest()))
with open(root / "independent.csv","w",newline='') as out:
    writer=csv.DictWriter(out,fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
for step in (0.5,0.25):
    for protons in (64,20):
        selected=[r for r in rows if r['dx']==step and r['protons']==protons]
        print(step,protons,'mean projected rms',np.mean([r['rms_projected'] for r in selected]),
            'max h rms',max(r['rms_curlh'] for r in selected), 'max defect',max(r['peak_difference'] for r in selected))
