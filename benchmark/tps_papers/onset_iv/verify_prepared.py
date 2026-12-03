#!/usr/bin/env python3
"""Post-fit check of the native preparation → frozen IV experiment. Never called by generation."""
import argparse
import hashlib
import json
from pathlib import Path
import tomllib

import numpy as np
from scipy.special import roots_legendre, wofz

from prepared_inputs import observations
from verify import CASES, WINDOWS, checked_bytes, fit_rows, measure, require


def ambient(h, sp):
    mean, var = (h[f'{sp}_parallel_{k}'] for k in ('mean', 'variance'))
    if sp == 'i':
        return np.array([mean]), np.ones(1), np.sqrt(var)
    w = np.asarray(h['e_counts']) / h['Ne']
    edges = np.asarray(h['e_edges'])
    x = (edges[:-1]+edges[1:])/2
    x -= w @ x
    width = 0.35
    return mean + x*np.sqrt((var-width**2)/(w @ (x*x))), w, width


def energy_pitch(d, n):
    """Energy/signed-return pitch integration, independent of Julia's velocity-marginal FFT."""
    x, weights = roots_legendre(n)
    lo, hi = d['emin_kev'], d['emax_kev']
    E = (lo+hi)/2 + x*(hi-lo)/2
    p = d['number_flux_index']
    ew = weights*(hi-lo)/2 * E**(-p) * (1-p)/(hi**(1-p)-lo**(1-p))
    gamma = 1+E/510.99895069
    beta = np.sqrt(1-gamma**-2)
    q = 299792458*beta/d['v0_m_s']
    D = 4*d['length_m']*d['nu_s_inv']/((d['mirror_ratio']-1)*d['v0_m_s'])
    muc = np.sqrt(1-1/d['mirror_ratio'])
    # At the fall endpoint, the return switches from fall to plateau at delay=fall.
    knee = np.minimum(muc, 2*d['fall']*q/(D+np.hypot(D, 2*d['fall']*q)))
    velocities, masses = [], []
    for a, b in ((np.zeros_like(knee), knee), (knee, np.full_like(knee, muc))):
        mu = (a+b)[:,None]/2 + (b-a)[:,None]*x/2
        delay = D*mu/(q[:,None]*(1-mu**2))
        inj_t = d['cutoff']+d['fall']-delay
        flux = np.clip(np.minimum(inj_t/d['rise'], delay/d['fall']), 0, 1)
        wt = (d['amplitude']*ew*(b-a)/q/gamma)[:,None] * weights*flux*(1-(beta[:,None]*mu)**2)
        velocities.extend((-q[:,None]*mu).ravel()); masses.extend(wt.ravel())
    return np.array(velocities), np.array(masses)


def short_field(h, d, dt, beam, moments):
    """Direct triangular quadrature on [0,4] at the requested integration step."""
    K = 0.14
    t = dt*np.arange(round(4/dt)+1)
    def characteristic(moment):
        u, w, s = moment
        return np.exp(-0.5*(K*t*s)**2) * (np.exp(-1j*K*np.outer(t,u))@w)
    e, i = map(characteristic, moments)
    w, mass = beam
    b = np.exp(-1j*K*np.outer(t,w))@mass
    free = (1e-12/(1j*K))*(i-e)
    free[0] = 0
    kernel = t*(h['ne']*e + h['ni']/d['bath_proton_mass_ratio']*i + b)
    field = free.copy()
    for j in range(1, len(t)):
        field[j] -= dt*np.dot(kernel[1:j][::-1], field[1:j])  # both half endpoints vanish
    return field[::round(1/dt)]


def susceptibility(z, moment):
    u, w, s = moment
    y = (z-u)/(np.sqrt(2)*s)
    return -(w @ (1+1j*np.sqrt(np.pi)*y*wofz(y)))/s**2


def verify(primary, prepared, compact, base, half_dt, half_dv):
    driver, hashes, states = observations(primary)
    grids = {'base': (base, 0.1, 4), 'half_dt': (half_dt, 0.05, 4), 'half_dv': (half_dv, 0.1, 8)}
    beam = energy_pitch(driver, 96)
    results = {}
    for key, (path, dt, padding) in grids.items():
        stored = tomllib.loads((path/'primary.toml').read_text())
        require(stored == {'input_sha256': hashes}, f'{key}: IV fits refer to different preparation inputs')
        rows = fit_rows(path); records = {}
        for name, h in states.items():
            _, raw, _, discrepancy, refits = measure(path, name, rows)
            moments = [ambient(h, sp) for sp in ('e', 'i')]
            prefix = short_field(h, driver, dt, beam, moments)
            prefix_error = np.max(np.abs(prefix-raw[:len(prefix)]))/np.max(np.abs(prefix))
            require(prefix_error < 3e-7, f'{key}/{name}: direct complex startup mismatch {prefix_error}')
            seed, mode = name.removeprefix('fast').split('_'); branch = Path('seed'+seed)/mode
            def digest(relative):
                return hashes[(branch/relative).as_posix()]
            done = tomllib.loads(checked_bytes(prepared/branch/'complete.toml', digest('complete.toml')).decode())
            p = prepared/branch/'response.toml'; blob = checked_bytes(p, done['response_sha256']); pole = tomllib.loads(blob.decode())
            require(pole['t'] == h['t'] and pole['histogram_sha256'] ==
                    digest(f"histograms/tau_{h['t']:011.6f}.toml"), f'{name}: pole belongs to different histogram')
            full = pole['full']; K = full['K']; z = complex(full['phase_real'], full['phase_imag'])
            require(K == 0.14 and np.isfinite(z) and K*z == complex(full['omega_real'], full['growth']),
                    f'{name}: mismatched acoustic pole convention')
            chi = h['ne']*susceptibility(z,moments[0]) + h['ni']/driver['bath_proton_mass_ratio']*susceptibility(z,moments[1])
            residual = abs(chi + beam[1] @ (1/(beam[0]-z)**2) - K*K)
            require(residual < 1e-9, f'{name}: held-out pole fails independent susceptibility {residual}')
            for w, f in zip(WINDOWS, refits):
                row = rows[name,w]; require(row['dt'] == dt and row['padding'] == padding and
                    abs(row['beam_response_mass']-beam[1].sum()) < 2e-7, f'{key}/{name}: wrong grid or beam mass')
                require(f['growth'] * full['growth'] > 0 and abs(f['growth'] - full['growth']) < 2e-7 and
                        abs(f['omega'] - full['omega_real']) < 2e-6, f'{key}/{name}/{w}: field and pole disagree')
            historical = json.loads(checked_bytes(compact/f'{name}_reference.json', CASES[name]))['fitted_growth']
            records[name] = dict(windows=refits, pole_growth=full['growth'], pole_omega=full['omega_real'],
                primary_fit_minus_pole=refits[0]['growth']-full['growth'], historical_fit=historical,
                fresh_minus_historical_fit=refits[0]['growth']-historical, independent_pole_residual=residual,
                filter_relative_error=discrepancy, direct_prefix_relative_error=prefix_error,
                beam_dv=rows[name,WINDOWS[0]]['beam_dv'], response_sha256=hashlib.sha256(blob).hexdigest())
        results[key] = records
    refine = {}
    for name in states:
        b,t,v = (results[g][name] for g in grids)
        require(b['beam_dv'] == t['beam_dv'] == 2*v['beam_dv'], f'{name}: refinements are not independent')
        changes = [[x['growth']-y['growth'] for x,y in zip(g['windows'],b['windows'])] for g in (t,v)]
        require(max(map(abs,changes[0])) < 1e-7 and max(map(abs,changes[1])) < 2e-8, f'{name}: unresolved growth under refinement')
        refine[name] = dict(half_dt_minus_base=changes[0],half_dv_minus_base=changes[1])
    return dict(schema='prepared_frozen_iv_check/1', input_sha256=hashes, grids=results, refinements=refine)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('primary','prepared','compact','base','half_dt','half_dv'):
        p.add_argument(key, type=Path)
    print(json.dumps(verify(**vars(p.parse_args())), indent=2, allow_nan=False))
