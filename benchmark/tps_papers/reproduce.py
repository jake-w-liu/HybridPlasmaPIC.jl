#!/usr/bin/env python3
"""Generate the three papers' supported datasets in Julia, then compare them to the independent archives."""
import argparse
import csv
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile


if __package__:
    from .run_io import THREADS, check_publication, file_digest as digest, julia_environment, publish_directory
else:
    from run_io import THREADS, check_publication, file_digest as digest, julia_environment, publish_directory

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]


def run(papers, requested, julia, refine):
    import numpy as np
    import scipy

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
    env = {**os.environ, **THREADS, 'PYTHON': sys.executable, 'PYTHONDONTWRITEBYTECODE': '1'}
    jl = [str(Path(julia).absolute()), '--startup-file=no', '--history-file=no', '--project=' + str(PACKAGE)]
    runtime = julia_environment(jl, env)
    check_publication(out.parent)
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
        if julia_environment(jl, env) != runtime:
            raise RuntimeError('Julia version or active manifest changed during the reference run')
        receipt = dict(schema='tps-paper-data/1', scope='Specular electrostatic poles, trapped-source equilibrium, frozen dielectric poles and linear field histories. Not full-f particle preparation, open modes or nonlinear work.',
            jobs_passed=jobs, temporal_and_velocity_refinements=refine, git_head=rev,
            source_sha256={str(f.relative_to(PACKAGE)):digest(f) for f in sorted(set(entrypoints))},
            julia_manifest_file=runtime[1].name, julia_manifest_sha256=runtime[2],
            primary_input_sha256={name:digest(raw/name) for name in inputs},
            julia=runtime[0], python=platform.python_version(),
            numpy=np.__version__, scipy=scipy.__version__, architecture=platform.machine(),
            artifacts_sha256={str(f.relative_to(stage)):digest(f) for f in sorted(stage.rglob('*')) if f.is_file()})
        (stage/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
        publish_directory(stage, out)
    print(f'{len(jobs)} generation/comparison jobs passed; {out / "receipt.json"}')


def main(argv=None):
    if __package__:
        from . import studies
    else:
        import studies

    choices = studies.available_studies()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog='Extended studies in this checkout:\n' + '\n'.join(f'  {k}: {v}' for k, v in choices.items()))
    p.add_argument('papers', type=Path, help='parent of the unpacked research archives')
    p.add_argument('output', type=Path, help='new directory beneath an existing parent')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--refine', action='store_true', help='refine the default frozen field histories in time and velocity')
    mode.add_argument('--study', action='append', choices=choices, metavar='NAME',
                      help='run a named extended study instead of the default generators; repeat to combine studies')
    p.add_argument('--prepared-root', type=Path, metavar='DIR',
                   help='use trusted completed preparation runs for a prepared-state consumer instead of generating them')
    p.add_argument('--history-pin', nargs=2, action='append', default=[], metavar=('SEED', 'SHA256'),
                   help='trusted retained-history completion digest for a fresh forecast or wave with --prepared-root; repeat per seed')
    p.add_argument('--reset-pin', nargs=2, action='append', default=[], metavar=('SEED', 'SHA256'),
                   help='trusted reset completion digest for a fresh wave with --prepared-root')
    p.add_argument('--julia', default='julia', help='Julia executable (default: julia on PATH)')
    a = p.parse_args(argv)
    if not a.study:
        if a.prepared_root is not None or a.history_pin or a.reset_pin:
            p.error('--prepared-root, --history-pin and --reset-pin require a prepared-state --study')
    elif len(a.study) != len(set(a.study)):
        p.error('specify each --study only once')
    # Set before a primary decoder imports NumPy, not just in the Julia child.
    os.environ.update(THREADS)
    try:
        if not a.study:
            return run(a.papers, a.output, a.julia, a.refine)
        studies.run_studies(a.papers, a.output, a.julia, a.study, a.prepared_root, a.history_pin, a.reset_pin)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        p.exit(1, f'{p.prog}: {exc}\n')


if __name__ == '__main__':
    main()
