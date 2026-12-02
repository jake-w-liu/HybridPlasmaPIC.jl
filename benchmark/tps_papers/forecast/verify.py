#!/usr/bin/env python3
"""Score already generated Julia predictions against primary held-out measurements and archived calculations."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import tomllib

CROSSINGS = '76bf2951c189b670eb69c1f395667f9cec662ad4a3c3782518e0ce0dd35c5e32'
SKEW = '4ed282735b7e547270678edf54e9959eabe73fb0b8e6685024c91f3b46472318'
DRIVER = '48da534e3ade929e55c5e35127a32306fb76e56aef5b51069e772399509cb94c'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pinned(path, sha):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == sha, f'unexpected reference bytes: {path}')
    return json.loads(data)


def number(v):
    x = float(v)
    require(math.isfinite(x), f'nonfinite number {v!r}')
    return x


def table(file, key, size):
    with file.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == size, f'{file.name}: expected {size} rows, got {len(rows)}')
    require(all(None not in r and None not in r.values() for r in rows), f'{file.name}: incomplete CSV row')
    result = {key(r): r for r in rows}
    require(len(result) == size, f'{file.name}: duplicate keys')
    return result


def verify(study, forecast, observation):
    inp = study/'compact_inputs'
    archive = pinned(inp/'onset/results.json', CROSSINGS)
    skref = pinned(study/'review/parallel_skewness.json', SKEW)
    driver = pinned(inp/'driver.json', DRIVER)
    manifest = pinned(inp/'onset/manifest.json', archive['input_manifest_sha256'])
    expected = {'onset/'+r['file']: r['sha256'] for r in manifest['records']}
    initial_files = {'onset/'+r['file']: r['sha256'] for r in manifest['records'] if r['time'] == archive['initial_time']}
    for folder, files in [(forecast, initial_files), (observation, expected)]:
        hashes = tomllib.loads((folder/'inputs.toml').read_text())['inputs']
        require(hashes == dict(files, **{'driver.json': DRIVER}), f'wrong input set in {folder}/inputs.toml')
    def case(row): return int(row['seed']), number(row['h']), row['ion']
    def tau(r): return round(number(r['time']), 10)
    def case_time(r): return *case(r), tau(r)
    forecasts = table(forecast/'forecast.csv', case, 36)
    profiles = table(forecast/'predicted_states.csv', case_time, 216)
    measurements = table(observation/'observed.csv', case_time, 216)
    refinement = table(forecast/'refinement.csv', lambda r: int(r['seed']), 3)
    shapes = table(forecast/'shape.csv', lambda r: (tau(r), round(number(r['shape']), 10)), 1681)
    boundaries = table(forecast/'boundary.csv', lambda r: (int(r['seed']), tau(r)), 123)
    skewness = table(observation/'skewness.csv', lambda r: (int(r['seed']), tau(r)), 18)
    errors = {}
    def close(kind, a, b, tol):
        if b is None:
            require(a == '', f'{kind}: missing minimum was replaced by {a!r}')
            return
        require(a != '', f'{kind}: spurious missing value')
        err = abs(number(a)-number(b))
        require(err <= tol, f'{kind}: computed {a}, reference {b}, |difference|={err} > {tol}')
        errors[kind] = max(errors.get(kind, 0.), err)
    def probe(row, core, label, atol=3e-9):
        for k, tol in [('phase', 3e-11), ('P', atol)]:
            close(label+'_'+k, row[k], None if core is None else core[k], tol)
    contained = 0
    max_miss_us = max_increment = 0.
    primary = []
    for r in archive['forecasts']:
        key = (r['seed'], r['electron_bandwidth'], r['ion_model'])
        row, pred = forecasts[key], r['prediction']
        require(pred is not None, 'reference forecast was not a crossing')
        close('crossing_time', row['time'], pred['time'], 2e-10)
        for k, tol in [('current', 2e-9), ('density', 3e-10), ('impulse', 2e-9)]:
            close('crossing_'+k, row[k], pred[k], tol)
        probe(row, pred['core'], 'crossing')
        max_increment = max(max_increment, abs(number(row['increment_residual'])))
        prev, bracket = None, None
        for v in r['comparisons']:
            k = (*key, v['time'])
            pr, actual = profiles[k], measurements[k]
            probe(pr, v['predicted_core'], 'prediction'); probe(actual, v['actual_core'], 'observation')
            close('prediction_slope', pr['slope'], v['predicted_slope'], 2e-9)
            close('observation_slope', actual['slope'], v['actual_slope'], 5e-12)
            close('drive', actual['current'], v['current'], 5e-12)
            close('forward_drive', pr['current'], v['current'], 5e-12)
            close('forward_density', pr['density'], v['density'], 5e-12)
            close('forward_impulse', pr['impulse'], v['impulse'], 5e-11)
            max_increment = max(max_increment, abs(number(pr['increment_residual'])))
            if bracket is None and prev is not None and prev['P'] and actual['P'] and number(prev['P']) <= 0 < number(actual['P']):
                bracket = [number(prev['time']), number(actual['time'])]
            prev = actual
        require(bracket == r['actual_bracket']['time'], f'held-out bracket mismatch: {key}')
        time = number(row['time']); inside = bracket[0] <= time <= bracket[1]
        require(inside == r['prediction_in_actual_bracket'], f'wrong bracket membership: {key}')
        contained += int(inside)
        max_miss_us = max(max_miss_us, max(bracket[0]-time, time-bracket[1], 0.)/driver['nu_s_inv']*1e6)
        if key[1:] == (.35, 'Gaussian'):
            fine = refinement[key[0]]
            close('refined_time', fine['time'], time, 2e-9)
            close('refined_current', fine['current'], row['current'], 8e-9)
            close('refined_phase', fine['phase'], row['phase'], 8e-10)
            max_increment = max(max_increment, abs(number(fine['increment_residual'])))
            pred_slope = number(profiles[(*key,160.15)]['slope']); obs_slope = number(measurements[(*key,160.15)]['slope'])
            primary.append(dict(seed=key[0], time=time, current=number(row['current']), bracket=bracket,
                                slope_relative_error_at_end=pred_slope/obs_slope-1))
    require(contained == archive['predictions_in_actual_bracket'], 'wrong number of forecast misses')
    land = archive['landscape']; missing = 0; max_shape_moment_change = 0.
    for i, t in enumerate(land['time']):
        nt = round(t,10); base = shapes[(nt,0.)]
        for j, shape in enumerate(land['lambda']):
            row = shapes[(nt,round(shape,10))]
            close('shape_current', row['current'], land['signed_current'][i], 5e-12)
            close('shape_P', row['P'], land['P'][i][j], 3e-9)
            close('shape_phase', row['phase'], land['phase'][i][j], 3e-11)
            missing += int(row['P']=='')
            max_increment = max(max_increment, abs(number(row['increment_residual'])))
            max_shape_moment_change = max(max_shape_moment_change,
                *(abs(number(row[k])-number(base[k])) for k in ('e_mean','e_variance','i_mean','i_variance')))
        for b in land['boundaries']:
            row = boundaries[(b['seed'],nt)]
            close('boundary_shape', row['shape'], b['lambda_critical'][i], 2e-8)
            close('boundary_current', row['current'], land['signed_current'][i], 5e-12)
    require(max_shape_moment_change < 2e-12 and max_increment < 2e-11, 'source/current/moment identity failed')
    mismatches = []; positive = dict.fromkeys(('kinetic','gauss2','gc3'), 0)
    for r in (x for x in skref['rows'] if x['group']=='onset'):
        key = (r['seed'],r['t']); row = skewness[key]
        close('skewness', row['skewness'], r['skewness'], 2e-12)
        close('skew_phase', row['phase'], r['phase'], 2e-8)
        for k in positive:
            # Reference uses interpolated H; generator uses the continuous beam angular integral.
            close('skew_'+k, row[k], r[k], 2e-6)
            positive[k] += int(bool(row[k]) and number(row[k])>0)
        if (number(row['kinetic'])>0) != (bool(row['gc3']) and number(row['gc3'])>0):
            mismatches.append(key)
    require(positive==skref['onset_positive'] and len(mismatches)==18-skref['onset_gc3_agreement'], 'skewness sign-count mismatch')
    return dict(primary=primary, measured_bracket_hits=contained, forecasts=len(forecasts),
                max_miss_microseconds=max_miss_us, shape_points=len(shapes), missing_shape_minima=missing,
                max_shape_moment_change=max_shape_moment_change, max_current_increment_error=max_increment,
                skew_positive=positive, skew_misses=mismatches, max_abs_difference=errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path, help='kinetic_transition directory')
    parser.add_argument('forecast', type=Path)
    parser.add_argument('observations', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.study,args.forecast,args.observations),indent=2,allow_nan=False))
