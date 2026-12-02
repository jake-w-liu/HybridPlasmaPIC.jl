"""Render two panels from newly evolved fields and the post-hoc matched profile only."""
import argparse
import csv
from pathlib import Path
import tomllib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from numpy.polynomial.legendre import legvander


def render(on,off,comparison,out):
    meta=tomllib.loads((on/'extraction.toml').read_text());n=meta['n']; d=meta['d']; dx=32/n
    control=tomllib.loads((off/'extraction.toml').read_text())
    if not meta['energetic'] or control['energetic'] or any(meta[k]!=control[k] for k in ('n','d','dt','grid','ky')):
        raise ValueError('figure requires matched driven/removal histories')
    with (comparison/'overlaps.csv').open() as stream:rows=list(csv.DictReader(stream))
    selected={int(r['parity']):r for r in rows if r['principal_pick']=='true' and int(r['requested'])==40
              and float(r['t1'])==meta['tmax'] and float(r['t1'])-float(r['t0'])==300}
    if set(selected)!={-1,1}:raise ValueError('missing post-hoc comparison')
    with (on/'modes.csv').open() as stream:candidates=list(csv.DictReader(stream))
    for p,sel in selected.items():
        same=[r for r in candidates if all(r[k]==sel[k] for k in ('parity','t0','t1','requested','order','gamma','omega'))]
        if len(same)!=1:raise ValueError('comparison is not from this pulse extraction')
    fig,(a,b)=plt.subplots(1,2,figsize=(9.0,3.5),constrained_layout=True)
    colors={-1:'#645095',1:'#197465'}
    for folder,tag,ls in [(on,'energetic','-'),(off,'removed','--')]:
        rows=list(csv.DictReader((folder/'norms.csv').open()))
        for p in (-1,1):
            sel=[r for r in rows if int(r['parity'])==p and float(r['time'])>0]
            a.semilogy([float(r['time']) for r in sel],[float(r['electric_over_B0']) for r in sel],ls,c=colors[p],lw=0.9,label=f'{tag}, {p:+d}')
    a.set(xlabel=r'$t\omega_p$',ylabel=r'$\Vert E_{\rm source}\Vert/\Vert B_z(0)\Vert$',title='(a) Fresh pulse evolution');a.legend(fontsize=8)
    z=np.linspace(-1,1,33);x=(np.arange(n)[:,None]+.5+z/2)*dx-16
    for p in (-1,1):
        def values(name,deg):
            co=np.fromfile(comparison/f'{name}_folded_p{p}.c128',dtype='<c16').reshape(6,n//2,deg)[0]
            allx=np.vstack((co,-p*co[::-1]*(-1.)**np.arange(deg)))/np.sqrt(2)
            return (allx*np.sqrt((2*np.arange(deg)+1)/dx))@legvander(z,deg-1).T
        vf,vr=values('pulse',d),values('open',6)
        biggest=vr.ravel()[np.argmax(abs(vr))]; rot=np.conj(biggest)/abs(biggest)
        for v,ls,lab in ((vf,'-',f'pulse {p:+d}'),(vr,'--',f'open {p:+d}')):
            y=(v*rot).real/abs(biggest)+1.2*p
            # Distinct DG cells; do not draw continuity across cell jumps.
            for j in range(n):b.plot(x[j],y[j],ls,c=colors[p],lw=1.0,label=lab if not j else None)
    b.set(xlabel=r'$x\omega_p/c$',ylabel=r'aligned Re $E_x$ (offset)',title='(b) Independently matched profiles');b.legend(fontsize=8)
    if out.exists():raise FileExistsError(out)
    fig.savefig(out);plt.close(fig)


if __name__=='__main__':
    q=argparse.ArgumentParser();[q.add_argument(k,type=Path) for k in ('on','off','comparison','output')]
    a=q.parse_args();render(a.on,a.off,a.comparison,a.output)
