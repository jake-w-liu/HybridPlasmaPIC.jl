"""Reassemble a small production IVP in scratch; compare states at multiple times.
No archived field/operator/JSON is opened. The only input data is a fresh Julia run.
Use extended-long-double Python on macOS for the trapped geometry.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import tomllib
import numpy as np


def check(root, out, duration):
    here = Path(__file__).resolve().parent
    if np.finfo(np.longdouble).eps >= np.finfo(float).eps:
        raise RuntimeError('extended precision required for independent geometry')
    m = tomllib.loads((out/'run.toml').read_text())
    if not m['complete'] or m['grid'] != 'pilot' or not 1 <= duration <= m['tmax']:
        raise ValueError('require a completed fresh pilot trajectory and a valid duration')
    raw = (out/'fields.c128').read_bytes()
    if hashlib.sha256(raw).hexdigest() != m['field_sha256']:
        raise ValueError('damaged Julia trajectory')
    fields = np.frombuffer(raw, dtype='<c16').reshape(m['count'],6,-1)
    with (out/'audits.csv').open() as stream:
        audits={float(r['time']):r for r in csv.DictReader(stream)}
    with TemporaryDirectory() as temp:
        work = Path(temp)
        for index in [here.parent/'p2physics/orbit_sources.sha256',here/'pulse_sources.sha256']:
            for line in index.read_text().splitlines():
                key, name = line.split(); data = (root/name).read_bytes()
                if hashlib.sha256(data).hexdigest() != key:
                    raise ValueError(f'unrecognized source {name}')
                child = work/name; child.parent.mkdir(parents=True,exist_ok=True); child.write_bytes(data)
        sys.path.insert(0,str(work/'research_v4/stationary'))
        import stationary_initial_value as production
        # Linux-only /proc display in the published driver; skip ONLY that metadata
        # field on macOS. No numerical method or input is replaced.
        if not Path("/proc/self/status").is_file():
            production.current_rss_mib = lambda: None
        from stationary_initial_value import InitialValueModel, EquilibriumParameters
        p = EquilibriumParameters(ambient_density=.002,broad_width=8.,broad_power=6,
            barrier_position=4.,barrier_width=2/3,corrugation_amplitude=.1,
            corrugation_width=16/3,corrugation_wavenumber=3.2,
            center_beam_fraction=.005 if m['energetic'] else 0.,
            center_density=1.0 if m['energetic'] else .995)
        keys=['n','degree','maxwell_degree','orbit_degree','energy_order','orbit_subcells',
              'geometry_order','exterior_nx','cold_nx','perpendicular_degree','phase_subdivisions',
              'dt','lead','buffer','ramp','damping','ky','omega_c']
        ivp = InitialValueModel(**{k:m[k] for k in keys},energy_width=m['energy_panel_width'],
            length=32.,parity=0,equilibrium_parameters=p)
        ivp.initialize();worst=0.; blocks=np.zeros(6); weak_error=0.
        for i in range(0, round(duration/m['dt'])+1):
            t=i*m['dt']
            if i: ivp.step(audit_charge=t in audits)
            if i and t in audits:
                weak=ivp.last_diagnostics['weak_charge_and_Gauss_constraints'][-1]
                pairs=[('continuity','charge_continuity'),('gauss','electric_Gauss'),('magnetic','magnetic_Gauss')]
                for key,label in pairs:
                    for short,typ in [('abs','absolute'),('rel','relative')]:
                        ref=weak[f'{label}_{typ}_residual']; native=float(audits[t][f'{key}_{short}'])
                        rel=abs(native-ref)/max(abs(ref),1e-300);weak_error=max(weak_error,rel)
                        if not rel<2e-8:raise ValueError(f'failed independent {key}/{short} at t={t}: {rel}')
            if t != int(t):continue
            x=ivp.field.reshape(6,-1)[:,ivp.inner]; delta=fields[int(t)]-x
            rel=np.linalg.norm(delta)/np.linalg.norm(x);worst=max(worst,rel)
            for j in range(6):
                if np.linalg.norm(x[j])>1e-16*np.linalg.norm(x):
                    blocks[j]=max(blocks[j],np.linalg.norm(delta[j])/np.linalg.norm(x[j]))
            if int(t) in {0,1,2,5,10,duration}:
                print(f't={t} Python-vs-Julia relative field {rel:.9g}',flush=True)
        print(f'{out.name}: max relative {worst:.9g}; by component: {blocks}; independent 64-test weak diagnostics: {weak_error:.8g}',flush=True)
        if not worst<2e-9 or not np.all(blocks<2e-8):raise ValueError('independent trajectory disagrees')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);p.add_argument('--duration',type=int,default=30)
    a=p.parse_args();check(a.root,a.out,a.duration)
