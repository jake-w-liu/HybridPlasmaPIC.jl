#!/usr/bin/env python3
"""Generate the three papers' supported datasets in Julia, then compare them to the independent archives."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def run(papers, requested, julia, refine):
    papers = papers.resolve(strict=True)
    out = requested.parent.resolve(strict=True) / requested.name
    if out.is_symlink() or out.exists():
        raise FileExistsError(f'output must be a new directory: {out}')
    surface = (papers / 'surface_velocity_correlations').resolve(strict=True)
    trapped = (papers / 'priority2_research').resolve(strict=True)
    onset = (papers / 'priority3_complete').resolve(strict=True)
    compact = onset / 'kinetic_transition/compact_inputs'
    if any(root == out or root in out.parents for root in (surface, trapped, onset)):
        raise ValueError('output must be outside the three research archives')
    # Copy only the five primary inputs for the two evolution/dispersion consumers.
    # The two other generators take no paper directory at all.
    julia = shutil.which(julia)
    if not julia:
        raise FileNotFoundError('Julia executable not found; pass --julia or set PATH')
    env = dict(os.environ, PYTHON=sys.executable, PYTHONDONTWRITEBYTECODE='1',
               OPENBLAS_NUM_THREADS='1', JULIA_NUM_THREADS='1', OMP_NUM_THREADS='1')
    jl = [julia, '--startup-file=no', '--history-file=no', '--project=' + str(PACKAGE)]
    py = [sys.executable, '-B']
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)
        stage, raw = work/'outputs', work/'primary'
        stage.mkdir(); raw.mkdir(); logs = stage/'checks'; logs.mkdir()
        inputs = ['driver.json', *[f'fast{s}_{r}.npz' for s in (744,746) for r in ('history','reset')]]
        for name in inputs:
            shutil.copyfile(compact/name, raw/name)
        jobs = []
        def execute(key, args, suffix='log'):
            file = logs / f'{key}.{suffix}'
            with file.open('w') as stream:
                result = subprocess.run(list(map(str,args)), cwd=PACKAGE, env=env, stdout=stream, stderr=subprocess.PIPE, text=True)
            if result.stderr:
                (logs/f'{key}.stderr').write_text(result.stderr)
            if result.returncode:
                raise RuntimeError(f'{key} exited {result.returncode}\n{file.read_text()[-1200:]}\n{result.stderr[-2400:]}')
            jobs.append(key)
        variants = [('onset_iv','0.1','4')]
        if refine:
            variants += [('onset_iv_half_dt','0.05','4'), ('onset_iv_half_dv','0.1','8')]
        execute('generate_surface', [*jl, HERE/'surface/generate.jl', stage/'surface'])
        execute('generate_trapped', [*jl, HERE/'trapped/generate.jl', stage/'trapped'])
        execute('generate_onset', [*jl, HERE/'onset/generate.jl', raw, stage/'onset'])
        for key, dt, pad in variants:
            execute('generate_'+key, [*jl, HERE/'onset_iv/generate.jl', raw, stage/key, dt, pad])
        execute('verify_surface', [*py, HERE/'surface/verify.py', stage/'surface', surface])
        execute('verify_trapped', [*py, HERE/'trapped/verify.py', stage/'trapped', trapped], 'json')
        execute('verify_onset', [*jl, HERE/'onset/verify.jl', compact, stage/'onset'], 'toml')
        for key, _, _ in variants:
            execute('verify_'+key, [*py, HERE/'onset_iv/verify.py', stage/key, compact], 'json')
        if refine:
            def primary_fits(key):
                with (stage/key/'fits.csv').open() as stream:
                    return {r['case']: {k:float(r[k]) for k in ('growth','dt','beam_dv')}
                            for r in csv.DictReader(stream) if (float(r['lower']),float(r['upper']))==(0.45,0.85)}
            original, temporal, velocity = (primary_fits(v[0]) for v in variants)
            differences = {}
            for case, base in original.items():
                t, v = temporal[case], velocity[case]
                change_t, change_v = t['growth']-base['growth'], v['growth']-base['growth']
                if not (t['dt'] * 2 == v['dt'] == base['dt'] and t['beam_dv'] == v['beam_dv']*2 == base['beam_dv']
                        and abs(change_t)<1e-7 and abs(change_v)<2e-8):
                    raise ValueError(f'{case}: time and beam-velocity refinements are not independently resolved')
                differences[case] = dict(half_dt_minus_primary=change_t, half_dv_minus_primary=change_v)
            (logs/'refinement.json').write_text(json.dumps(differences,indent=2,allow_nan=False)+'\n')
        entrypoints = [*HERE.rglob('*.jl'), *HERE.rglob('*.py'), *PACKAGE.glob('src/verification/tps_*.jl'),
                       PACKAGE/'Project.toml', PACKAGE/'src/HybridPlasmaPIC.jl', PACKAGE/'validation/mode_history.jl']
        git, rev = shutil.which('git'), None
        if git and (PACKAGE/'.git').exists():
            rev = subprocess.check_output([git, '-C', str(PACKAGE), 'rev-parse', 'HEAD'], text=True).strip()
        receipt = dict(schema='tps-paper-data/1', scope='Specular electrostatic poles, trapped-source equilibrium, frozen dielectric poles and linear field histories. Not full-f particle preparation, open modes or nonlinear work.',
            jobs_passed=jobs, temporal_and_velocity_refinements=refine, git_head=rev,
            source_sha256={str(f.relative_to(PACKAGE)):digest(f) for f in sorted(set(entrypoints))},
            julia_manifest_sha256=digest(PACKAGE/'Manifest.toml') if (PACKAGE/'Manifest.toml').is_file() else None,
            primary_input_sha256={name:digest(raw/name) for name in inputs},
            julia=subprocess.check_output([julia,'--version'], text=True).strip(), python=platform.python_version(),
            numpy=np.__version__, scipy=scipy.__version__, architecture=platform.machine(),
            artifacts_sha256={str(f.relative_to(stage)):digest(f) for f in sorted(stage.rglob('*')) if f.is_file()})
        (stage/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
        if out.is_symlink() or out.exists():
            raise FileExistsError(f'destination created during run: {out}')
        stage.rename(out)
    print(f'{len(jobs)} generation/comparison jobs passed; {out / "receipt.json"}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('papers',type=Path,help='parent of the three unpacked research archives')
    p.add_argument('output',type=Path,help='new directory beneath an existing parent')
    p.add_argument('--refine',action='store_true',help='also halve the time step and, separately, the beam velocity spacing')
    p.add_argument('--julia',default='julia',help='Julia executable (default: julia on PATH)')
    a=p.parse_args();run(a.papers,a.output,a.julia,a.refine)
