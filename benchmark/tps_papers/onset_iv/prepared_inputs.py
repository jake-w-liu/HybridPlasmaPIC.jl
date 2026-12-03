#!/usr/bin/env python3
"""Decode the four full-count native end-of-fall observations. No poles or field traces are inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tomllib

# Use qualified benchmark sibling names. Adding prepare/ directly would shadow
# onset_iv/verify.py with prepare/verify.py when the post-fit checker imports us.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onset.primary_inputs import DRIVER, DRIVER_FIELDS, checked, emit_driver, field
from prepare.driver import DRIVERS


def require(ok, message):
    if not ok:
        raise ValueError(message)


def observations(root):
    report = json.loads(checked(root/'driver.json', DRIVER))
    phys = {k: report[k] for k in DRIVER_FIELDS}
    stem, flux_digest, meta_digest = DRIVERS[str(phys['fall'])]
    require(DRIVER == meta_digest, 'prepared and frozen physical drivers differ')
    start = phys['cutoff']; t = start + phys['fall']
    end_file = f'tau_{t:011.6f}.toml'; start_file = f'tau_{start:011.6f}.toml'
    hashes, states = {'driver.json': DRIVER}, {}

    def record(path, expected=None):
        blob = path.read_bytes() if expected is None else checked(path, expected)
        hashes[path.relative_to(root).as_posix()] = hashlib.sha256(blob).hexdigest()
        return tomllib.loads(blob.decode('utf-8'))

    for seed in (744, 746):
        start_hashes = []
        for mode in ('history', 'reset'):
            label = f'fast{seed}_{mode}'
            path = root/f'seed{seed}'/mode
            run = record(path/'run.toml'); done = record(path/'complete.toml')
            require(run['schema'] == 'tps_prepare_run_v1' and run['mode'] == mode and
                    run['seed'] == seed and run['nref'] == 200000 and run['start'] == start and
                    run['dt_max'] == 0.0025 and run['bath'] is True and run['escape'] == 150 and
                    run['theta_i'] == 0.5 and run['mass'] == 1836.15267 and
                    run['heat_grid_ns_nq_ntheta'] == [384, 2049, 2049],
                    f'{label}: not the nominal prepared branch')
            require(run['physical'] == phys and run['json_sha256'] == DRIVER and
                    run['npz_sha256'] == flux_digest and run['driver_path'] ==
                    'exploration_next/mirror/'+stem+'.npz', f'{label}: driver identity mismatch')
            require(done['schema'] == 'tps_prepare_complete_v2' and
                    done['run_sha256'] == hashes[(path/'run.toml').relative_to(root).as_posix()],
                    f'{label}: completion not bound to this run')
            require(done['end'] == t + 0.25 and
                    done['observation_times'].count(t) == 1 and done['observation_times'].count(start) == 1,
                    f'{label}: incomplete end-of-fall observation')
            start_digest = done['histogram_sha256'][start_file]
            require(isinstance(start_digest, str) and len(start_digest) == 64 and
                    all(c in '0123456789abcdef' for c in start_digest), f'{label}: invalid cutoff digest')
            # Identical longitudinal observations do not establish identical
            # transverse markers, ledger or RNG. Both branches must start at
            # the same full preparation checkpoint, bound by each run/receipt.
            parent = run['prepared_from']
            cutoff = done['checkpoint_sha256'][start_file.removesuffix('.toml')]
            require(parent['origin'] in ('bound_preparation_v2', 'historical_v1_independently_pinned_checkpoint')
                    and isinstance(cutoff, str) and len(cutoff) == 64
                    and all(c in '0123456789abcdef' for c in cutoff)
                    and parent['checkpoint_sha256'] == cutoff, f'{label}: inconsistent cutoff checkpoint')
            start_hashes.append((start_digest, cutoff))
            h = record(path/'histograms'/end_file, done['histogram_sha256'][end_file])
            require(h['schema'] == 'tps_prepare_observer_v1' and h['t'] == t and
                    h['nref'] == run['nref'], f'{label}: wrong observer schema, time or marker count')
            data = {k: h[k] for k in ('t', 'nref', 'ne', 'ni', 'beam_current')}
            for sp in ('e', 'i'):
                v = h[sp]; data['N'+sp] = v['count']
                for key in ('counts', 'edges'):
                    data[sp+'_'+key] = v[key]
                data[sp+'_parallel_mean'] = v['mean']
                data[sp+'_parallel_variance'] = v['variance']
            states[label] = data
        require(start_hashes[0] == start_hashes[1], f'seed {seed}: different cutoff observations or checkpoints')
    return report, hashes, states


def main(root):
    report, hashes, states = observations(root)
    print('[input_sha256]')
    for key, value in hashes.items():
        field(json.dumps(key), value)
    emit_driver(report)
    for name, data in states.items():
        print(f'[observations."{name}"]')
        for key, value in data.items():
            field(key, value)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('primary', type=Path)
    main(parser.parse_args().primary)
