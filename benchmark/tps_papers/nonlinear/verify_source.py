"""Independent operator test only: compare Julia against the analytic angular
susceptibility and independently projected collision integrals. No wave output
is generated here; the reference source implementations are hash-pinned.
"""
import argparse
import io
import json
from pathlib import Path
import sys
import tomllib

import numpy as np
from scipy.integrate import quad

from primary import checked, DRIVER, HIST

SOURCES = {'beam_response/beam_response.py': 'd63ce1488d8bfd59eb6e3c15fb2a1f3bb99adc0738ba00a4cf7d6c10b1185e53',
           'beam_response/causal_beam.py': 'eea142b433b5cfe78a98209bb547dd0c64f80c6165d56d9c0512f0f2280c88af',
           'stability/stability_scan.py': '36fd0b42295f690ec575cb59ed25f003335c7359166439343a3105b71759ff52'}


def verify(root, probe):
    d = tomllib.loads(probe.read_text())
    compact = root / 'kinetic_transition/compact_inputs'
    driver = json.loads(checked(compact / 'driver.json', DRIVER))
    for name, sha in SOURCES.items():
        checked(root / 'exploration_next' / name, sha)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root / 'exploration_next/beam_response'))
    from causal_beam import CausalMirrorBeam
    beam = CausalMirrorBeam.from_metadata(driver, 160)
    t = np.array(d['source_time'])
    if len(t) != 1002 or (t[0], t[-1]) != (160.1125, 160.155) or 160.15 not in t or not np.all(np.diff(t)>0):
        raise ValueError('incomplete source clock')
    now = [beam.moments(tj) for tj in t]
    dn = np.array([row['total_density'] for row in now]); dn = dn[0]-dn
    sources = [max(abs(np.array(d['current'])-np.array([row['net_current'] for row in now]))),
               max(abs(np.array(d['density_change'])-dn))]
    if len(d['response']) != 45:
        raise ValueError('incomplete response probes')
    angular = max(abs(complex(*r['value'])-beam.response(complex(*r['z']), r['time'])) for r in d['response'])
    branch = 'reset' if d['case'] == 'positive_reset' else 'history'
    z = np.load(io.BytesIO(checked(compact / f'fast744_seed_{branch}.npz', HIST[branch])), allow_pickle=False)
    parts = []
    for s,m in [('e',1.),('i',driver['bath_proton_mass_ratio'])]:
        total = 0.
        for bg,n in [('e',z['ne']),('i',z['ni'])]:
            var = np.diag(z[bg+'_cov']); A = np.mean(np.diag(z[s+'_cov'])[:2])+np.mean(var[:2])
            B = var[2]; u = .0385-z[bg+'_parallel_mean']
            val, _ = quad(lambda x: np.sqrt(x)/(1+2*x)**2/np.sqrt(1+2*B/A*x)*np.exp(-u*u/A*x/(1+2*B/A*x)),
                          0, np.inf, epsabs=1e-12, epsrel=1e-12)
            total += n*2*val/np.sqrt(np.pi*A)
        parts.append(total/m**2*driver['nu_s_inv']/driver['omega_pe_s_inv'])
    diff = max(abs(np.array(d['D'])/(np.array(parts)*(2 if d['case']=='diffusion2' else 1))-1))
    print(json.dumps(dict(case=d['case'], source_max_abs=sources, max_angular_abs=angular,
                          diffusion_relative=diff, initial_gauss=d['initial_gauss']), indent=2, allow_nan=False))
    if not(max(sources)<3e-13 and angular<2e-5 and diff<1e-11 and d['initial_gauss']<1e-16):
        raise ValueError('source/operator check failed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('root',type=Path);p.add_argument('probe',type=Path)
    a=p.parse_args();verify(a.root,a.probe)
