"""Compare *after* generation. Require complete provenance-matched endpoints.

Archive waveform samples are offset by one step from the regular Julia output.
Interpolate the native trace IN TIME for that comparison only. Complex endpoint
coefficients, phase and velocity nodes, and the directly accumulated work use
no interpolation/rephasing/rescaling. Never call this from the generator.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tomllib

import numpy as np

from primary import checked

BUNDLE = 'ec1d226ebcb08b9c68ec839d12ba8cd30e3153e337c213dcf997c6953a611a23'
MATRIX = '2a910cf35b412659f3e6c4b20bd7901d58f792b24a1313eab165775a4e27a527'
CASES = ['reference', 'time', 'grid', 'harmonics', 'diffusion2', 'positive_history', 'positive_reset', 'half_amplitude']


def check(condition, message):
    if not condition:
        raise ValueError(message)


def table(path):
    data = np.genfromtxt(path, names=True, delimiter='\t', ndmin=1)
    for col in data.dtype.names:
        check(np.isfinite(data[col]).all(), f'nonfinite {path}/{col}')
    return data


def check_case_config(conf, c):
    check(conf['schema'] == 'tps-nonlinear-radau-v1' and conf['velocity_nodes'] == c['nodes_per_species']
          and conf['harmonics'] == c['harmonics'] and conf['dtmax'] == c['maximum_plasma_time_step']
          and conf['cfl'] == c['advection_fraction'] and conf['start'] == 160.1125
          and conf['corner'] == 160.15 and conf['stop'] == 160.155
          and np.isclose(conf['initial_wave_energy'], c['initial_electric_energy'], rtol=1e-13, atol=0),
          'physical case configuration mismatch')


def check_ledger(h, status, energy_limit):
    for name, limit in [('energy_error', energy_limit), ('current_error', 2e-12), ('gauss_error', 2e-12)]:
        check(np.max(np.abs(h[name])) <= status['max_'+name] < limit, 'invalid ledger maximum: '+name)
    last = h[-1]
    check(status['additional_work'] == last['extra'] and
          status['work_difference'] == last['work']-last['refwork']-last['extra'], 'inconsistent work ledger')


def verify(root, input_dir, run, panels):
    conf = tomllib.loads((run/'run.toml').read_text()); status = tomllib.loads((run/'status.toml').read_text())
    h = table(run/'history.tsv'); case = conf['case']; N,H = conf['velocity_nodes'],conf['harmonics']
    check(hashlib.sha256((input_dir/'inputs.toml').read_bytes()).hexdigest() == status['input_sha256'] == conf['input_sha256'] and
          conf['code_sha256'] == status['code_sha256'], 'inconsistent provenance')
    matrix = json.loads(checked(root/'exploration_next/quasilinear/fast744_fixed_work_comparison.json', MATRIX))
    c = matrix['cases'][CASES.index(case)]; raw = json.loads(checked(root/c['output'], c['raw_sha256']))
    check_case_config(conf, c)
    check(status['status'] == raw['status'] == 'completed' and status['endpoint'] == status['tau'] == h['tau'][-1] == 160.155 and
          conf['start'] == 160.1125 and 160.15 in h['tau'] and status['step'] == h['step'][-1] == raw['steps'],
          'incomplete/non-matching discretization')
    gaps = np.diff(h['step']); check(h['step'][0]==1 and (gaps>0).all() and max(gaps)<=25 and (np.diff(h['tau'])>0).all(), 'incomplete trajectory')
    check_ledger(h, status, 5e-12)
    check(min(h['min_e'].min(),h['min_i'].min())>=-2e-12, 'realizability failed')
    z=np.load(io.BytesIO(checked(root/'kinetic_transition/compact_inputs/phase_space/inputs.npz', BUNDLE)),allow_pickle=False)
    key='half_seed' if case=='half_amplitude' else case
    zget=lambda k:z[f'{key}__{k}']
    report={'case':case,'step':int(h['step'][-1]),'max_energy_error':status['max_energy_error'],
            'max_gauss_error':status['max_gauss_error'],'max_current_error':status['max_current_error'],
            'direct_work':float(h['extra'][-1]),'work_subtraction_defect':float(h['work'][-1]-h['refwork'][-1]-h['extra'][-1]),
            'final_additional_Ehat':float(h['additional_Ehat'][-1]),'final_wave_energy':float(h['wave_energy'][-1]),
            'loss':float(h['loss'][-1]),'source_energy':float(h['source'][-1])}
    def compare(name,actual,expected,rel_tol,abs_tol):
        a=np.asarray(actual);b=np.asarray(expected)
        check(a.shape==b.shape and a.size>0 and np.isfinite(a).all() and np.isfinite(b).all(), 'bad arrays: '+name)
        err=float(max(abs(a-b).ravel()));scale=float(max(abs(b).ravel()))
        report[name]={'max_abs':err,'max_relative_to_peak':err/scale if scale else None}
        check(err<=abs_tol+rel_tol*scale,f'{case}: {name} error {err:.9g}, scale {scale:.9g}, atol={abs_tol}, rtol={rel_tol}')

    def arr(path,shape,dtype=float):
        data=np.fromfile(path,dtype=dtype);check(data.size==int(np.prod(shape)) and np.isfinite(data).all(),f'bad {path}')
        return data.reshape(shape,order='F')

    last=raw['trajectory'][-1]; E=arr(run/'field.bin',(H,),complex)
    compare('field_complex',E,zget('E_code'),1e-5,1e-19)
    compare('field_energy_from_state',[sum(abs(E)**2)],[h['wave_energy'][-1]],2e-13,1e-35)
    compare('final_work',[report['direct_work']],[last['additional_work_direct_integral']],2e-6,2e-13)
    compare('final_excess_field',[h['additional_Ehat'][-1]],[last['additional_E0']/conf['nu_ratio']],2e-5,3e-10)
    compare('lab_beam_work',[h['beam_work'][-1]],[last['beam_wave_work']],2e-5,3e-17)
    compare('reference_work',[h['refwork'][-1]],[last['reference_mean_field_work']],0,2e-12)
    # Closed-form net energy of both thermal half-injections; legacy raw rows
    # counted only the first half of the completed step. Seed field energy is
    # separate here. Never calibrate the dynamics to that reporting convention.
    compare('final_particle_gain',[h['gain_e'][-1],h['gain_i'][-1]],last['additional_particle_energy'],2e-5,5e-12)
    compare('final_internal',[h['internal_e'][-1],h['internal_i'][-1]],last['resolved_additional_internal_energy'],2e-5,5e-12)
    compare('final_loss',[h['loss'][-1]],[last['numerical_field_energy_loss']],2e-5,5e-22)
    indices=zget('native_indices');v=arr(input_dir/'e_v.bin',(N,));f=arr(run/'species1_f.bin',(N,));ref=arr(run/'species1_ref.bin',(N,));g=arr(run/'species1_g.bin',(N,H),complex)
    dn=(v[1]-v[0])*sum(ref)-raw['configuration']['ne_seed']
    compare('complete_source_energy',[h['source'][-1]],[dn*conf['source_theta']/4],0,2e-12)
    check(np.array_equal(v[indices],zget('e_v')), 'native velocity grid mismatch')
    for name,a,expected,atol in [('mean',f[indices],zget('e_f'),5e-12),('reference',ref[indices],zget('e_reference'),5e-12),
              ('delta_mean', (f-ref)[indices],zget('e_f')-zget('e_reference'),5e-12),('modes',g[indices].T,zget('e_modes_code'),1e-14)]:
        compare(name,a,expected,1e-6 if name in ['modes','delta_mean'] else 0,atol)
    # Verify actual image arrays, including solver-to-paper Fourier convention.
    surface=table(panels/'phase_space.tsv'); idx=(zget('e_v')>=0)&(zget('e_v')<=.085); vv=zget('e_v')[idx]
    phi=2*np.pi*np.arange(256)/256; expected=zget('e_f')[idx]-zget('e_reference')[idx]
    pp=zget('e_modes_code')[:,idx].conj();signed=np.r_[-np.arange(H,0,-1),np.arange(1,H+1)]
    expected=expected+(np.exp(-1j*phi[:,None]*signed)@np.concatenate([pp[::-1].conj(),pp])).real
    check(np.array_equal(surface['w'].reshape(-1,len(vv))[0],vv),'surface velocity order')
    compare('phase_grid',np.unique(surface['phi']),phi,0,4e-15)
    compare('phase_space',surface['delta_f'].reshape(expected.shape),expected,2e-6,7e-12)
    slopes=table(panels/'slopes.tsv');check(np.array_equal(slopes['w'],zget('e_v')), 'slope velocity order')
    compare('mean_slope',slopes['slope_mean'],zget('e_mean_slope'),1e-6,3e-11)
    compare('ref_slope',slopes['slope_ref'],zget('e_reference_slope'),0,3e-11)
    rows=raw['trajectory']
    archive_series=lambda k:np.array([r[k] for r in rows])
    t=archive_series('time_collision_units'); check(t[0]==h['tau'][0] and t[-1]==h['tau'][-1] and np.all(np.diff(t)>0),'time bounds')
    # Report interpolation error separately from strict endpoint comparisons.
    trace=table(panels/'finite_work.tsv');check(np.array_equal(trace['tau'],h['tau']), 'trace export mismatch')
    # Even an unresolved signed signal must be exported faithfully. This check
    # is against the *native* arrays, with no smoothing or absolute tolerance.
    for col, native in [('positive_field_norm', np.sqrt(h['wave_energy'])),
                        ('additional_Ehat_x1e4', 1e4*h['additional_Ehat']),
                        ('additional_work_x1e7', 1e7*h['extra'])]:
        check(np.allclose(trace[col],native,rtol=8*np.finfo(float).eps,atol=0), 'changed native trace: '+col)
    floor=max(1e-12,status['max_energy_error'],abs(report['work_subtraction_defect']))
    archive_floor=max(1e-12,raw['max_energy_error'],abs(last['additional_work_subtraction_difference']))
    for name,a,b,atol in [('field_norm_trace',trace['positive_field_norm'],np.sqrt(archive_series('wave_energy')),2e-11),
            ('source_field_trace',trace['additional_Ehat_x1e4']*1e-4,archive_series('additional_E0')/conf['nu_ratio'],3e-10),
            ('work_trace',trace['additional_work_x1e7']*1e-7,archive_series('additional_work_direct_integral'),1e-14)]:
        y=np.interp(t,trace['tau'],a)
        if name=='work_trace' and max(abs(b))<=archive_floor:
            # A relative/pointwise match below either numerical resolution is
            # NOT the paper's physical claim. Retain that strict test and its
            # failures explicitly. Instead require both complete histories to
            # be below their respective independently measured ledger floor.
            err=float(max(abs(y-b))); scale=float(max(abs(b)))
            strict_bound=atol+.015*scale
            report[name]=dict(interpretation='unresolved; no signed reproduction or ratio',
                max_abs=err,max_relative_to_peak=err/scale if scale else None,
                strict_pointwise_passed=bool(err<=strict_bound),strict_pointwise_bound=strict_bound,
                native_peak=float(max(abs(a))),archive_peak=scale,
                native_floor=floor,archive_floor=archive_floor)
            check(max(abs(a))<=floor and scale<=archive_floor, 'sub-floor control became resolved')
        else:
            compare(name,y,b,.015,atol)
    # Current and energy inferred independently from all velocity bins at endpoint.
    vi=arr(input_dir/'i_v.bin',(N,));fi=arr(run/'species2_f.bin',(N,));dv=v[1]-v[0];di=vi[1]-vi[0]
    J=di*np.dot(vi,fi)-dv*np.dot(v,f);compare('lab_current',[J],[last['current']],0,4e-12)
    ig=arr(run/'species2_g.bin',(N,H),complex);bg=arr(run/'beam.bin',(conf['beam_nodes'],H),complex)
    charge=di*ig.sum(0)-dv*g.sum(0)-bg.sum(0)
    compare('gauss_from_state',charge,1j*zget('k')*E,0,1e-12)
    report['resolution_floor']=floor;report['resolved']=abs(report['direct_work'])>100*floor
    check(report['resolved']==(case!='positive_reset') and abs(report['work_subtraction_defect'])<2e-12,'work resolution test')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['root','input_dir','run','panels']:
        p.add_argument(name,type=Path)
    print(json.dumps(verify(**vars(p.parse_args())),indent=2,allow_nan=False))
