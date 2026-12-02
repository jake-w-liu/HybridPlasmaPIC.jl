#!/usr/bin/env python3
"""Read-only post-generation verification; no archived characteristic solver is imported."""
import argparse
import csv
import hashlib
import io
import json
import math
import sys
from pathlib import Path

import numpy as np

from check_modes import check_mode

MANIFEST = '1ebf676b8900d690d051d4d301cd15fae3522e713eb529d2480278860596fdd2'
SMOOTH = 'results/smooth_boundary/'
PRIMARY = (0., .1, .2, .3, .5, .7, 1.)
WIDTHS = dict(coarse=PRIMARY, refined=PRIMARY, narrow=(.01,.03), quadrature=(.3,), domain=(.3,))
STEMS = dict(coarse='width_scan_coarse', refined='width_scan_refined', narrow='narrow_barrier_limit',
             quadrature='quadrature_refinement', domain='domain_cutoff_refinement')
BOTH = [('correlated', 1), ('correlated', -1), ('control', 1), ('control', -1)]
PARAMS = 'h wall_points time_order time_scale velocity_order tail left_potential time_cutoff velocity_cutoff'
POLES = ('campaign ell kind sign p U d kabs ' + PARAMS + ' n nt nv table_bytes omega_r gamma border_r '
         'border_i equation_error unscaled_error update evaluations sheet_current')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def manifest(data):
    d = {}
    for line in data.decode().splitlines():
        sha, path = line.split('  ', 1)
        require(path not in d, f'duplicate receipt entry: {path}')
        d[path] = sha
    return d


class Reference:
    def __init__(self, root):
        self.root = root
        raw = (root/'MANIFEST.sha256').read_bytes()
        require(digest(raw) == MANIFEST, 'SVC reference MANIFEST.sha256 does not match pin')
        self.hashes = manifest(raw)
        self.used = set()

    def raw(self, path):
        raw = (self.root/path).read_bytes()
        require(digest(raw) == self.hashes[path], f'reference SHA-256 mismatch: {path}')
        self.used.add(path)
        return raw

    def arrays(self, name):
        with np.load(io.BytesIO(self.raw(SMOOTH + name)), allow_pickle=False) as f:
            return dict(f)


def numeric(path, fields):
    with path.open(encoding='utf-8') as f:
        require(f.readline().rstrip('\r\n').split(',') == fields.split(), f'wrong header: {path}')
        a = np.loadtxt(f, delimiter=',', comments=None, ndmin=2)
    require(a.shape[1] == len(fields.split()) and a.shape[0] > 0 and np.isfinite(a).all(), f'bad numeric array in {path}')
    return tuple(a.T)


def keyed_rows(path, fields, keys, strings):
    result = {}
    with path.open(encoding='utf-8',newline='') as f:
        rows = csv.DictReader(f, strict=True)
        require(rows.fieldnames == fields.split(), f'wrong header: {path}')
        for row in rows:
            where = f'{path.name}:{rows.line_num}'
            require(None not in row and None not in row.values(), f'wrong number of columns: {where}')
            for key in row.keys() - set(strings.split()):
                value = float(row[key])
                require(math.isfinite(value), f'nonfinite {key}: {where}')
                if key == 'sign':
                    require(value in (-1,1), f'invalid direction: {where}')
                    value = int(value)
                row[key] = value
            key = tuple(row[k] for k in keys.split())
            require(key not in result, f'duplicate {key}: {where}')
            result[key] = row
    return result


def check_receipt(out):
    expected = {'profile.csv','poles.csv','integral_wall.csv','fig6.csv'}
    for camp, widths in WIDTHS.items():
        for ell in widths:
            stem = f'{camp}/ell{round(100*ell)}/'
            expected.add(stem + 'knots.csv')
            expected.update(stem + f'{kind}_{sign}.csv' for kind, sign in (BOTH if camp in ('coarse','refined') else BOTH[:2]))
    receipt = (out/'generated.sha256').read_bytes()
    hashes = manifest(receipt)
    require(hashes.keys() == expected, 'missing/unexpected/partial generated manifest')
    actual = {f.relative_to(out).as_posix() for f in out.rglob('*') if f.is_file() or f.is_symlink()}
    require(actual == expected | {'generated.sha256'}, 'missing/unexpected generated files')
    for f, sha in hashes.items():
        require(digest((out/f).read_bytes()) == sha, f'generated SHA-256 mismatch: {f}')
    return digest(receipt)


class Audit:
    """Keep all numerical deviations (even failures); schema errors cannot be compared."""
    def __init__(self):
        self.worst, self.failures = {}, []

    def delta(self, label, a, b, tol, where):
        a, b = np.asarray(a), np.asarray(b)
        require(a.shape == b.shape, f'{where}/{label}: shape {a.shape} vs {b.shape}')
        diff = float(np.max(np.abs(a-b)))
        require(math.isfinite(diff), f'nonfinite {where}/{label}')
        if label not in self.worst or diff > self.worst[label]['abs']:
            self.worst[label] = {'abs': diff, 'where': where, 'limit': tol}
        if diff > tol:
            self.failures.append(f'{where}/{label}: {diff:.12g} exceeds {tol:g}')


def check_profile(out, ref, audit):
    x, V, cold, mid, hot, n, j, nc, jc = numeric(out/'profile.csv',
        'x_over_ell V n_cold n_mid n_hot density current control_density control_current')
    a = ref.arrays('edge_current_profile.npz')
    for label, measured, target, tol in [
        ('x',x,a['x_over_ell'],3e-14), ('V',V,a['V'],2e-12),
        ('components',np.array([cold,hot,mid]),a['component_density'],8e-15),
        ('density',n,a['density'],8e-15), ('flux',j,a['particle_current'],8e-15),
        ('control_density',nc,n,8e-15), ('control_current',jc,np.zeros_like(j),8e-15),
    ]:
        audit.delta('profile_'+label,measured,target,tol,'panel_a')
    # Panel (a) uses every fourth point of this denser profile, over [-3,7].
    panel_x = x[200:2201:4]
    audit.delta('panel_a_coordinates', panel_x, np.linspace(-3.,7.,501), 2e-14, 'panel_a')
    return dict(n=len(x), panel_points=len(panel_x), min_flux=float(min(j)), max_flux=float(max(j)))


def check_hard_wall(out, ref, audit):
    fields = 'kind sign nq nt omega_r gamma residual fine_nq fine_nt fine_omega_r fine_gamma fine_residual shift'
    rows = keyed_rows(out/'integral_wall.csv', fields, 'kind sign', 'kind')
    require(set(rows) == set(BOTH), 'missing/unexpected independent integral wall case')
    target = json.loads(ref.raw('results/main_results.json'))['main_poles']
    modes = {}
    for key, row in rows.items():
        kind, sign = key
        where = f'integral/{kind}/{sign}'
        w = complex(row['fine_omega_r'],row['fine_gamma'])
        w0 = complex(row['omega_r'],row['gamma'])
        require(tuple(row[k] for k in ('nq','nt','fine_nq','fine_nt')) == (32,64,64,128)
                and min(w.real,w.imag,w0.real,w0.imag) > 0 and 0 <= row['shift'] <= 2e-10
                and all(0 <= row[k] <= 5e-13 for k in ('residual','fine_residual')), f'unresolved {where}')
        z = complex(*target['factorized' if kind == 'control' else kind][str(sign)])
        audit.delta('integral_wall_archive', w, z, 2e-10, where)
        audit.delta('integral_wall_shift_consistency', abs(w-w0), row['shift'], 2e-15, where)
        modes[key] = w
    return modes


def reference_records(ref):
    records = {}
    for tag, stem in STEMS.items():
        rows = json.loads(ref.raw(SMOOTH + stem + '.json'))['records']
        require(sorted(r['ell'] for r in rows) == list(WIDTHS[tag]), f'bad reference widths: {tag}')
        cases = BOTH if tag in ('coarse','refined') else BOTH[:2]
        for r in rows:
            require(sorted((c['kind'],c['sign']) for c in r['cases']) == sorted(cases), f'bad reference cases: {tag}')
            for c in r['cases']:
                key = tag, r['ell'], c['kind'], c['sign']
                p = c['pole']
                require(p['success'] is True and abs(complex(*p['residual'])) < 1e-7
                        and 0 <= p['relative_equation_residual'] < 1e-9, f'unresolved archive {key}')
                records[key] = (r, complex(*p['omega']).conjugate())
    return records


def check_modes(out, ref, audit):
    rows = keyed_rows(out/'poles.csv', POLES, 'campaign ell kind sign', 'campaign kind')
    refs = reference_records(ref)
    require(rows.keys() == refs.keys(), 'missing or unexpected propagation/width/refinement case')
    modes, splines = {}, {}
    for key, r in rows.items():
        camp, ell, kind, sign = key
        where = '/'.join(map(str,key))
        arch, target = refs[key]
        require([r[k] for k in ('p','U','d','kabs')] == [2,.65,.9,.1] and r['kabs'] == arch['parameters']['k']
                and all(r[k] == arch['parameters'][k] for k in ['ell','U','d'] + PARAMS.split())
                and all(r[k] == arch[k] for k in ('n','nt','nv')), f'wrong model/resolution: {where}')
        require(r['table_bytes'] == 8*3*r['nt']*r['n']**2 <= 2500000000, f'wrong orbit storage size: {where}')
        require(2 <= r['evaluations'] <= 31 and r['evaluations'].is_integer(), f'invalid evaluation count: {where}')
        w = complex(r['omega_r'],r['gamma'])
        require(min(w.real,w.imag) > 0 and min(target.real,target.imag) > 0, f'not positive-frequency damping: {where}')
        require(0 <= r['equation_error'] <= 1e-10 and 0 <= r['unscaled_error'] <= 3e-6
                and 0 <= r['update'] <= 1e-10*(1+abs(w))
                and abs(complex(r['border_r'],r['border_i'])) <= 1e-9, f'unresolved bordered pole: {where}')
        audit.delta('archive_pole', w, target, 5e-7, where)
        J = ell*r['U']*np.log1p(-r['d']**2)/4 if kind == 'correlated' else 0.
        audit.delta('sheet_current',r['sheet_current'],J,8e-15,where)
        splines[key] = check_mode(r,out,ref,STEMS[camp],where,audit,numeric)
        modes[key] = w
    return modes, splines, {k: max(r[k] for r in rows.values()) for k in ('equation_error','unscaled_error')}


def figure_and_convergence(out, modes, splines, wall, audit):
    fields = 'level ell source gamma_plus gamma_minus control_plus control_minus ratio control_ratio'
    rows = keyed_rows(out/'fig6.csv', fields, 'level ell', 'level source')
    require(set(rows) == {('refined',e) for e in PRIMARY} | {('coarse',e) for e in PRIMARY[1:]}, 'incomplete Fig. 6 curve')
    panel = []
    for key, r in rows.items():
        tag, ell = key
        require(r['source'] == ('layer' if ell > 0 else 'specular_integral'), 'incorrect endpoint source')
        gp, gm, cp, cm = [(modes[tag,ell,*pair] if ell else wall[pair]).imag for pair in BOTH]
        audit.delta('figure_values', [r[k] for k in fields.split()[3:]], [gp,gm,cp,cm,gp/gm,cp/cm],2e-14,str(key))
        audit.delta('control_direction_splitting', cp, cm, 1e-9,str(key))
        panel.append(r)
    changes = []
    for ell in PRIMARY:
        dw, dg, df = [], [], []
        for kind, sign in BOTH:
            key = ell,kind,sign
            change = modes['refined',*key]-modes['coarse',*key]
            dw.append(abs(change)); dg.append(abs(change.imag)/modes['refined',*key].imag)
            a, b = splines['refined',*key], splines['coarse',*key]
            x = np.linspace(max(a.t[0],b.t[0]),min(a.t[-1],b.t[-1]),513)
            df.append(float(np.max(abs(a(x)-b(x)))))
        changes.append(dict(ell=ell,max_abs_pole=max(dw),max_relative_damping=max(dg),max_abs_phi=max(df)))
        if ell:
            audit.delta('finite_width_coarse_relative_damping',max(dg),0.,.00265,str(ell)) # manuscript: 0.26% (rounded)
            audit.delta('finite_width_coarse_sampled_phi',max(df),0.,1e-3,str(ell)) # φ is normalized to unity
        for tag in ('coarse','refined'):
            key = (tag,ell,'control')
            audit.delta('control_complex_splitting',modes[*key,1],modes[*key,-1],1e-9,str(key))
            audit.delta('control_mode_splitting',splines[*key,1].c,splines[*key,-1].c,1e-8,str(key))
    # The discrete hard wall is a *check*, not the independently computed panel endpoint.
    hard_errors = {tag: {f'{kind}/{s}': abs(modes[tag,0.,kind,s]-wall[kind,s]) for kind,s in BOTH}
                   for tag in ('coarse','refined')}
    for key, fine in hard_errors['refined'].items():
        require(fine < hard_errors['coarse'][key], f'specular spatial convergence failed: {key}')
    extrap = {}
    for d in (1,-1):
        w = (3*modes['narrow',.01,'correlated',d]-modes['narrow',.03,'correlated',d])/2
        delta = abs(w-wall['correlated',d])
        audit.delta('narrow_extrapolation_to_integral',delta,0.,1e-4,str(d))
        extrap[str(d)] = dict(omega_r=w.real, gamma=w.imag, abs_error=delta)
    additional = {tag: {str(s): abs(modes[tag,.3,'correlated',s]-modes['refined',.3,'correlated',s])
                        for s in (1,-1)} for tag in ('quadrature','domain')}
    for tag, shifts in additional.items():
        for d, shift in shifts.items():
            # Absolute change in ω: resolve much better than 0.1% of damping.
            audit.delta('relative_isolated_pole_change',shift / modes['refined',.3,'correlated',int(d)].imag,0.,1e-3,f'{tag}/{d}')
    return dict(panel=panel,combined_resolution_changes=changes,hard_wall_spatial_errors=hard_errors,
                narrow_extrapolation=extrap,isolated_pole_changes=additional)


def verify(out, paper):
    receipt = check_receipt(out)
    audit, ref = Audit(), Reference(paper)
    eq = check_profile(out,ref,audit)
    wall = check_hard_wall(out,ref,audit)
    modes, splines, err = check_modes(out,ref,audit)
    comparisons = figure_and_convergence(out,modes,splines,wall,audit)
    return dict(status='failed' if audit.failures else 'checked',generated_sha256=receipt,
                archive_manifest_sha256=MANIFEST,verified_reference_files=len(ref.used),
                characteristic_poles=len(modes),independent_integral_poles=len(wall),
                archived_field_sets=sum(p.endswith('.npz') and 'edge_current_profile' not in p for p in ref.used),
                sampled_equation_rows=3*len(modes),profile=eq,
                max_scaled_equation_error=err['equation_error'],max_unscaled_equation_error=err['unscaled_error'],
                measurements=audit.worst,**comparisons,failures=audit.failures)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path, help='completed Julia generation directory')
    ap.add_argument('paper', type=Path, help='read-only surface_velocity_correlations root')
    args = ap.parse_args()
    result = verify(args.output,args.paper)
    print(json.dumps(result,indent=2,allow_nan=False))
    sys.exit(1 if result['failures'] else 0)
