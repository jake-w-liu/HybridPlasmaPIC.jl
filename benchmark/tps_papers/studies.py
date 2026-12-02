"""Serial recipes for the opt-in TPS studies. The lane CLIs own the physics and checks."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]
STUDIES = {
    'surfacewave': 'Surface Figs. 1–5: specular waves and bulk stability.',
    'layer': 'Surface Fig. 6: smooth electrostatic reflecting layer.',
    'p2-modes': 'Native open EM/ES pairs, mirror and delayed EM pairs on both grids; work and refinement.',
    'p2-conditional': 'Fresh coarse EM pairs versus archived pulse histories and archived contour samples; no new IVP/count.',
    'p2-pulse-pilot': 'Fresh underresolved on/off pulse and blind time-domain diagnostics; not the paper IVP.',
    'p2-pulse': 'Paper-grid on/off IVP, blind mode extraction, band check and post-hoc open-mode comparison (costly).',
    'p2-corner': 'One fresh determinant corner in the P2 spectral rectangle; not a pole count.',
    'p2-census': 'Full fresh nested coarse contour (costly); compare determinants at shared archive nodes.',
    'p3-prepare': 'Fresh 200k-marker preparations 744/746, each with retained and reset branches.',
    'p3-controls': 'Both nominal preparations plus fall/step controls, full K sweeps and fixed-time resampling.',
    'p3-forces': 'Conditional collisional, residence and bath work from four fresh 3V branch states per branch; not wave work.',
    'p3-field': 'Linear fields from fresh end-of-fall observations; independent time and velocity refinements.',
    'p3-prepared-forecast': 'Forward predictions from three fresh retained histories; project held-out times only after prediction.',
    'p3-prepared-wave-seed': 'Shared positive neutral wave seed from fresh 744 retained/reset marginals; no time evolution.',
    'p3-prepared-wave': 'Both native nonlinear endpoints from that fresh 744 seed, with newly measured post-hoc 3V forces (costly).',
    'p3-forecast': 'Forward predictions from three archived initial observations; later observations for scoring only.',
    'p3-nonlinear': 'Nonlinear reference and common positive-seed endpoints from archived initial marginals.',
    'p3-nonlinear-matrix': 'All eight nonlinear endpoints and the work table from archived initial marginals (costly).',
}
# Integrated adapter recipes are selectable only in a checkout containing their lane CLIs.
PULSE = ('p2pulse/evolve.jl', 'p2pulse/extract.jl', 'p2pulse/check_band.py', 'p2pulse/check_dmd.py')
ADAPTERS = {
    'p2-census': ('p2modes/census.jl', 'p2modes/verify_full_census.py'),
    'p2-modes': ('p2modes/native.jl', 'p2modes/verify_power.py'),
    'p3-nonlinear': ('nonlinear/generate.jl', 'nonlinear/verify_rates.py'),
    'p3-nonlinear-matrix': ('nonlinear/generate.jl', 'nonlinear/verify_rates.py',
                            'nonlinear/work_table.jl', 'nonlinear/verify_matrix.py'),
    'p2-pulse-pilot': PULSE,
    'p2-pulse': (*PULSE, 'p2pulse/compare.jl', 'p2pulse/figure.py'),
    'p3-field': ('onset_iv/prepared_inputs.py', 'onset_iv/verify_prepared.py'),
    'p3-forces': ('prepare/force.jl', 'prepare/verify_force.py'),
    'p3-prepared-forecast': ('forecast/project_fresh.jl', 'forecast/verify_fresh.py'),
    'p3-prepared-wave-seed': ('prepared_wave/seed.jl', 'prepared_wave/verify_seed.py'),
    'p3-prepared-wave': ('prepared_wave/seed.jl', 'prepared_wave/verify_seed.py', 'prepared_wave/run.jl',
                         'prepared_wave/finish.jl', 'prepared_wave/verify_wave.py', 'prepare/force.jl', 'prepare/verify_force.py'),
}
PREPARED_CONSUMERS = {'p3-field', 'p3-forces', 'p3-prepared-forecast', 'p3-prepared-wave-seed', 'p3-prepared-wave'}


def available_studies():
    return {k: v for k, v in STUDIES.items() if all((HERE/f).is_file() for f in ADAPTERS.get(k, ()))}


ARCHIVES = ('surface_velocity_correlations', 'priority2_research', 'priority3_complete')
THREADS = {k: '1' for k in ('JULIA_NUM_THREADS', 'JULIA_NUM_GC_THREADS', 'OMP_NUM_THREADS',
                             'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                             'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')}


@dataclass(frozen=True)
class ProducerPin:
    path: Path  # Filled by the successful local producing stage, never from an external input tree.


@dataclass(frozen=True)
class Stage:
    name: str
    phase: str
    script: str | None
    args: tuple = ()
    copies: tuple = ()  # Explicit (source, destination) whitelist for a primary-input stage.
    completion: Path | None = None  # Lane-owned TOML record with complete=true.
    seals: tuple = ()  # Bind subsequent stages to the producing stage's exact bytes.


def require_pins(option, pairs, seeds):
    pinned = {}
    for key, digest in pairs:
        if key in pinned or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError(f'duplicate seed or invalid lowercase SHA-256 in {option} {key}')
        pinned[key] = digest
    if set(pinned) != seeds:
        if not seeds:
            raise ValueError(f'{option} is only for an external branch required by the selected study')
        raise ValueError(f'provide one trusted {option} SEED SHA256 for each of {", ".join(sorted(seeds))}')
    return pinned


def plan(selected, papers, prepared_root=None, history_pins=(), reset_pins=()):
    """Relative destinations and command arguments are rooted in the *new* run directory."""
    if not selected or set(selected) - STUDIES.keys() or len(set(selected)) != len(selected):
        raise ValueError(f'expected distinct named studies, got {selected}')
    using_prepared = bool(set(selected) & PREPARED_CONSUMERS)
    if prepared_root is not None and (not using_prepared or {'p3-prepare', 'p3-controls'} & set(selected)):
        raise ValueError('--prepared-root requires a prepared-state consumer, not a preparation request')
    fresh_forecast = 'p3-prepared-forecast' in selected
    full_wave = 'p3-prepared-wave' in selected
    wave_seed = full_wave or 'p3-prepared-wave-seed' in selected
    force_seeds = (744, 746) if 'p3-forces' in selected else (744,) if full_wave else ()
    external = prepared_root is not None
    histories = ({'744', '746', '747'} if fresh_forecast else {'744'} if wave_seed else set()) if external else set()
    pinned = require_pins('--history-pin', history_pins, histories)
    resets = require_pins('--reset-pin', reset_pins, {'744'} if wave_seed and external else set())
    surface, p2, p3 = (papers / name for name in ARCHIVES)
    compact = p3 / 'kinetic_transition/compact_inputs'
    steps, scoring, directories = [], [], set()

    def folder(name):
        path = Path(name)
        directories.add(path)
        return path

    def primary(name, files):
        steps.append(Stage(name, 'primary', None, copies=tuple(files)))

    def command(name, script, *args, phase='generate', completion=None, seals=()):
        (scoring if phase == 'score' else steps).append(Stage(name, phase, script, args, completion=completion, seals=seals))

    def score(name, script, *args):
        command(name, script, *args, phase='score')

    if 'surfacewave' in selected:
        command('surfacewave', 'surfacewave/generate.jl', 'surfacewave')
        score('surfacewave-peak', 'surfacewave/verify_peak.jl', 'surfacewave/stability', 'peak-check')
        score('surfacewave-check', 'surfacewave/verify.py', 'surfacewave', surface)
    if 'layer' in selected:
        command('layer', 'layer/generate.jl', 'layer')
        score('layer-check', 'layer/verify.py', 'layer', surface)

    # Freeze amplitude-ranked pulse candidates before even solving the comparison poles.
    for label, grid in [('p2-pulse-pilot', 'pilot'), ('p2-pulse', 'paper')]:
        if label not in selected:
            continue
        pulse = folder(label)
        for pop in ('on', 'off'):
            stop = 600 if grid == 'paper' and pop == 'on' else 500
            command(f'{grid}-pulse-{pop}', 'p2pulse/evolve.jl', grid, pop, '0.5', stop, pulse/pop,
                    completion=pulse/pop/'run.toml')
            command(f'{grid}-extract-{pop}', 'p2pulse/extract.jl', pulse/pop, pulse/('dmd-' + pop))
        score(f'{grid}-pulse-band', 'p2pulse/check_band.py', pulse/'on', pulse/'off', pulse/'dmd-on',
              pulse/'dmd-off', pulse/'band.json')
        score(f'{grid}-pulse-dmd', 'p2pulse/check_dmd.py', pulse/'on', pulse/'dmd-on')

    if any(s.startswith('p2-') and s != 'p2-pulse-pilot' for s in selected):
        basis = folder('primary') / 'photon-basis.bin'
        command('p2-basis', 'p2modes/network_input.py', p2, basis, phase='primary')
        modes, conditional = 'p2-modes' in selected, 'p2-conditional' in selected
        if modes or conditional or 'p2-pulse' in selected:
            native = folder('native')
            for grid in (('coarse', 'fine') if modes else ('coarse',)):
                for parity in (-1, 1):
                    for kind in (('em', 'es') if modes else ('em',)):
                        cell = f'{grid}_{parity}_{kind}'
                        command('native-' + cell, 'p2modes/native.jl', basis, native/cell, grid, parity, kind)
                if modes:
                    score('budget-' + grid, 'p2modes/budgets.jl', native, grid)
                    score('budget-check-' + grid, 'p2modes/verify_power.py', p2, grid + '-pair',
                          Path('logs')/('budget-' + grid + '.out'))
            if modes:
                score('native-check', 'p2modes/verify.py', p2, native)
                score('native-refinement', 'p2modes/verify_refinement.py', native)
            else:
                for parity in (-1, 1):
                    score(f'native-check-{parity}', 'p2modes/verify.py', p2, native, '--case', 'coarse', parity, 'em')
            if 'p2-pulse' in selected:
                pulse = Path('p2-pulse')
                score('pulse-open-comparison', 'p2pulse/compare.jl', pulse/'dmd-on', native/'coarse_-1_em/open',
                      native/'coarse_1_em/open', pulse/'open-comparison')
                score('pulse-figure', 'p2pulse/figure.py', pulse/'dmd-on', pulse/'dmd-off', pulse/'open-comparison',
                      pulse/'figure4.pdf')
            if conditional:
                score('archived-pulse-and-contour', 'p2modes/conditional_inputs.py', p2, 'conditional-inputs')
                score('conditional-check', 'p2modes/conditional_checks.jl', 'conditional-inputs', native)
        for study, kind in [('p2-corner', 'corner'), ('p2-census', 'full')]:
            if study in selected:
                command(study, 'p2modes/census.jl', basis, study, kind,
                        completion=Path(study)/'complete.toml' if kind == 'full' else None)
                score(study + '-samples', 'p2modes/verify_corner.py', p2, study,
                      *(['--partial'] if kind == 'full' else []))
                if kind == 'full':
                    score('p2-census-certificate', 'p2modes/verify_full_census.py', p2, study,
                          '--output', 'p2-census-certificate.json')

    pair_seeds = ()
    if not external:
        if {'p3-prepare', 'p3-controls', 'p3-field', 'p3-forces'} & set(selected):
            pair_seeds = (744, 746)
        elif wave_seed:
            pair_seeds = (744,)
    generate_preps = bool(pair_seeds) or (fresh_forecast and not external)
    prepared = prepared_root if prepared_root is not None else Path('prepared')
    drivers = Path('primary/drivers')
    if generate_preps or force_seeds:
        # Use the decoder's named driver files, never the archive as the particle generator's input.
        if __package__:
            from .prepare.driver import DRIVERS
        else:
            from prepare.driver import DRIVERS
        falls = ['0.15']
        if generate_preps:
            falls.append('0.3')
        if 'p3-controls' in selected:
            falls.append('0.5')
        filenames = [Path('exploration_next/mirror') / (DRIVERS[fall][0] + ext)
                     for fall in falls for ext in ('.json', '.npz')]
        primary('preparation-drivers', ((p3 / f, drivers / f) for f in filenames))
    if pair_seeds:
        prepared = folder('prepared')
        for seed in pair_seeds:
            case = prepared / f'seed{seed}'
            branches = ('history', 'reset') if wave_seed and seed == 744 else ('history',) if fresh_forecast else ()
            command(f'prepare-{seed}', 'prepare/generate.jl', 'all', drivers, case, seed, 200000,
                    seals=tuple(case/m/'complete.toml' for m in branches))
            extra = []
            if 'p3-controls' in selected:
                spectrum = prepared / f'spectrum{seed}'
                conditional = folder(prepared / f'conditional{seed}')
                command(f'spectrum-{seed}', 'prepare/spectrum.jl', drivers, case, spectrum)
                for mode, offset in [('history', 150), ('reset', 250)]:
                    command(f'bootstrap-{seed}-{mode}', 'prepare/bootstrap.jl', drivers, case/mode,
                            conditional/mode, 200, seed*1000 + offset)
                extra = ['--spectrum', spectrum, '--conditional', conditional]
            score(f'prepare-check-{seed}', 'prepare/verify.py', p3, case, '--paper', *extra)
        if 'p3-controls' in selected:
            checkpoint = prepared / 'seed744/preparation/states/tau_0160.000000'
            controls = prepared / 'controls744'
            command('prepare-controls', 'prepare/controls.jl', drivers, checkpoint, controls)
            for kind in ('halfstep', 'original', 'slow'):
                score('control-check-' + kind, 'prepare/verify.py', p3, controls/kind,
                      '--branches-only', '--prepared', checkpoint)

    if fresh_forecast:
        cohort = folder('prepared-forecast')
        cases = []
        for seed in (744, 746, 747):
            case = prepared/f'seed{seed}'
            prep, hist, marker = case/'preparation', case/'history', case/'history/complete.toml'
            pin = pinned[str(seed)] if prepared_root is not None else ProducerPin(marker)
            if not external and seed not in pair_seeds:
                folder(case)
                dt = '0.02' if seed == 747 else '0.04'
                command(f'cutoff-{seed}', 'prepare/generate.jl', 'prepare', drivers, prep, seed, 200000, dt)
                command(f'retained-{seed}', 'prepare/generate.jl', 'branch', drivers, prep/'states/tau_0160.000000',
                        hist, 'history', '0.15', '0.0025', seals=(marker,))
            products = folder(cohort/f'seed{seed}')
            initial, later = products/'initial', products/'held-out'
            command(f'project-initial-{seed}', 'forecast/project_fresh.jl', 'initial', seed, pin, prep, hist, initial,
                    phase='primary')
            command(f'predict-{seed}', 'forecast/generate.jl', '--fresh', seed, initial, products/'predictions')
            score(f'project-held-out-{seed}', 'forecast/project_fresh.jl', 'observed', seed, pin, prep, hist, later)
            score(f'measure-{seed}', 'forecast/observed.jl', '--fresh', seed, later, products/'observations')
            cases.extend(('--case', seed, pin, prep, hist))
        score('prepared-forecast-check', 'forecast/verify_fresh.py', cohort, *cases)

    if wave_seed:
        wave = folder('prepared-wave')
        initial = Path('primary/wave-branches')
        geometry = Path('primary/wave-driver')
        driver = Path('exploration_next/mirror/r016_fall_sensitivity/cut160_fall0.15.json')
        primary('wave-driver', [(p3/driver, geometry/driver)])
        wave_records = [Path('seed744')/mode/name for mode in ('history', 'reset')
                        for name in ('run.toml', 'complete.toml', 'histograms/tau_0160.112500.toml')]
        primary('wave-initial-branches', [(prepared/r, initial/r) for r in wave_records])
        hpin, rpin = ((pinned['744'], resets['744']) if external else
                      tuple(ProducerPin(prepared/'seed744'/m/'complete.toml') for m in ('history', 'reset')))
        pair = wave/'pair'
        command('wave-seed', 'prepared_wave/seed.jl', geometry, initial, hpin, rpin, pair, seals=(pair/'pair.toml',))
        pair_pin = ProducerPin(pair/'pair.toml')
        score('wave-seed-check', 'prepared_wave/verify_seed.py', p3, prepared, pair, pair_pin, hpin, rpin)
        if full_wave:
            for mode in ('history', 'reset'):
                run = wave/mode
                command('wave-run-' + mode, 'prepared_wave/run.jl', pair, pair_pin, mode, run,
                        seals=(run/'complete.toml',))  # No step limit or resume; prefixes have no completion.

    if 'p3-field' in selected:
        field_input = Path('primary/field')
        records = [Path(f'seed{s}') / mode / name for s in (744, 746) for mode in ('history', 'reset')
                   for name in ('run.toml', 'complete.toml', 'histograms/tau_0160.150000.toml')]
        primary('end-of-fall-inputs', [(compact/'driver.json', field_input/'driver.json'),
                                       *((prepared/f, field_input/f) for f in records)])
        fields = folder('field')
        grids = [('base', '0.1', '4'), ('half-dt', '0.05', '4'), ('half-dv', '0.1', '8')]
        for grid, dt, padding in grids:
            command('field-' + grid, 'onset_iv/generate.jl', '--prepared', field_input, fields/grid, dt, padding)
        score('field-check', 'onset_iv/verify_prepared.py', field_input, prepared, compact,
              *(fields/grid for grid, _, _ in grids))

    if 'p3-forecast' in selected:
        initial = Path('primary/forecast')
        names = ['driver.json', *(f'onset/s{s}_tau_0160.11250.npz' for s in (744, 746, 747))]
        primary('forecast-initial', ((compact/n, initial/n) for n in names))
        command('forecast', 'forecast/generate.jl', initial, 'forecast')
        score('later-observations', 'forecast/observed.jl', compact, 'measurements')
        score('forecast-check', 'forecast/verify.py', compact.parent, 'forecast', 'measurements')

    matrix = 'p3-nonlinear-matrix' in selected
    if matrix or 'p3-nonlinear' in selected:
        inputs = folder('primary/nonlinear')
        outputs = folder('nonlinear')
        cases = ['reference', 'positive_history', 'positive_reset']
        if matrix:
            cases.extend(['time', 'grid', 'harmonics', 'diffusion2', 'half_amplitude'])
        sources = {}
        for case in cases:
            branch = 'reset' if case == 'positive_reset' else 'history'
            seed = 'positive' if case.startswith('positive_') else ('fine' if case == 'grid' else 'standard')
            if (branch, seed) not in sources:
                src = inputs / (branch + '-' + seed)
                command('decode-' + src.name, 'nonlinear/primary.py', p3, branch, seed, src, phase='primary')
                sources[branch, seed] = src
            src = sources[branch, seed]
            run, panels = outputs/case, outputs/('panels-' + case)
            command('nonlinear-' + case, 'nonlinear/generate.jl', src, run, case)
            command('panels-' + case, 'nonlinear/panels.jl', src, run, panels)
            score('nonlinear-check-' + case, 'nonlinear/verify.py', p3, src, run, panels)
            score('nonlinear-rates-' + case, 'nonlinear/verify_rates.py', p3, run, panels)
        base = sources['history', 'standard']
        command('nonlinear-source', 'nonlinear/source_probe.jl', base, outputs/'source.toml', 'reference')
        score('nonlinear-source-check', 'nonlinear/verify_source.py', p3, outputs/'source.toml')
        score('nonlinear-seed-check', 'nonlinear/verify_seeds.jl', base, sources['history', 'positive'],
              sources['reset', 'positive'])
        if matrix:
            command('work-table', 'nonlinear/work_table.jl', outputs/'work_table.tsv', *(outputs/c for c in cases))
            score('work-table-check', 'nonlinear/verify_matrix.py', p3, outputs/'work_table.tsv')

    # Measure the conditional 3V force only after prospective wave evolution. It is never a solver input.
    for seed in force_seeds:
        for mode in ('history', 'reset'):
            src = prepared/f'seed{seed}'/mode
            target = folder(f'forces/seed{seed}')/mode
            command(f'force-{seed}-{mode}', 'prepare/force.jl', drivers, src, target, 96, 9301,
                    seals=(target/'complete.toml',) if full_wave and seed == 744 else ())
            score(f'force-check-{seed}-{mode}', 'prepare/verify_force.py', p3, src, target)

    if full_wave:
        # Finish and verify expect branches and forces under the same root. Project exactly the
        # records they check; do not write into a reused preparation or copy particle arrays.
        closed = Path('conditional-inputs/wave')
        files = [(prepared/r, closed/r) for r in wave_records]
        for mode in ('history', 'reset'):
            branch = Path('seed744')/mode
            for t in ('0160.112500', '0160.135000', '0160.150000', '0160.165000'):
                state = branch/'states'/('tau_' + t)/'checkpoint.toml'
                files.append((prepared/state, closed/state))
            for name in ('complete.toml', 'force.toml'):
                f = Path('forces')/branch/name
                files.append((f, closed/f))
        scoring.append(Stage('wave-force-closure', 'score', None, copies=tuple(files)))
        for mode in ('history', 'reset'):
            run, products = wave/mode, wave/('products-' + mode)
            args = (closed, pair, pair_pin, mode, run, ProducerPin(run/'complete.toml'),
                    ProducerPin(Path('forces/seed744')/mode/'complete.toml'), products)
            command('wave-products-' + mode, 'prepared_wave/finish.jl', *args, phase='score',
                    seals=(products/'complete.toml',))
            score('wave-check-' + mode, 'prepared_wave/verify_wave.py', p3, *args, ProducerPin(products/'complete.toml'))

    return directories, steps + scoring


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def execute(stage, work, jl, env, pins):
    name = stage.name
    receipt = dict(phase=stage.phase, status='incomplete', started=datetime.now(timezone.utc).isoformat())
    start = time.monotonic()
    print(f'[{stage.phase}] {name}', file=sys.stderr, flush=True)
    try:
        if stage.script is None:
            receipt['files'] = []
            for src, dst in stage.copies:
                target = work / dst
                target.parent.mkdir(parents=True, exist_ok=True)
                with (work/src).open('rb') as inp, target.open('xb') as out:
                    shutil.copyfileobj(inp, out)
                receipt['files'].append(dict(source=str(src), file=str(dst), sha256=sha(target)))
        else:
            script = HERE / stage.script
            interpreter = jl if script.suffix == '.jl' else [sys.executable, '-B']
            cmd = [*interpreter, str(script), *(pins[a.path] if isinstance(a, ProducerPin) else str(a) for a in stage.args)]
            log, err = Path('logs') / (name + '.out'), Path('logs') / (name + '.err')
            receipt.update(command=cmd, script_sha256=sha(script), stdout=str(log), stderr=str(err))
            with (work/log).open('xb') as stdout, (work/err).open('xb') as stderr:
                rc = subprocess.run(cmd, cwd=work, env=env, stdout=stdout, stderr=stderr).returncode
            receipt['exit_code'] = rc
            if rc:
                receipt['status'] = 'failed'
                raise RuntimeError(f'{name} exited {rc}; see {work / log} and {work / err}')
            if stage.completion is not None:
                import tomllib
                marker = work / stage.completion
                with marker.open('rb') as stream:
                    if tomllib.load(stream).get('complete') is not True:
                        raise ValueError(f'{name} did not complete; see {marker}')
                receipt['completion_sha256'] = sha(marker)
            if stage.seals:
                bound = {path: sha(work/path) for path in stage.seals}
                pins.update(bound)
                receipt['bound_sha256'] = {str(path): digest for path, digest in bound.items()}
        receipt['status'] = 'passed'
    finally:
        receipt['seconds'] = round(time.monotonic() - start, 3)
        write_json(work / 'receipts' / (name + '.json'), receipt)


def destination(papers, requested):
    parent = requested.parent.resolve(strict=True)
    if not parent.is_dir():
        raise NotADirectoryError(parent)
    out = parent / requested.name
    if out.exists() or out.is_symlink():
        raise FileExistsError(f'output must be a new directory: {out}')
    if any(out.is_relative_to(root) for root in [PACKAGE, papers, *((papers/n).resolve() for n in ARCHIVES)]):
        raise ValueError(f'choose an output outside the paper archives and package checkout: {out}')
    return out


def publish(work, out, receipt):
    # POSIX permits replacing an *empty* directory. Exclusively reserve its name first:
    # a plain exists()/rename() pair could replace an unrelated, newly created empty dir.
    out.mkdir(mode=0o700)
    write_json(work/'receipt.json', receipt)
    work.replace(out)


def require_nominal_force_branches(prepared):
    # The force CLI is intentionally usable on other runs. The *selected study* promises
    # these two nominal seeds and both branches; a renamed directory isn't that identity.
    import tomllib
    for seed in (744, 746):
        for mode in ('history', 'reset'):
            path = prepared/f'seed{seed}'/mode/'run.toml'
            with path.open('rb') as stream:
                run = tomllib.load(stream)
            if tuple(run.get(k) for k in ('seed', 'mode', 'nref', 'dt_max')) != (seed, mode, 200000, 0.0025):
                raise ValueError(f'{path}: expected the nominal 200k seed {seed} {mode} branch')


def run_studies(papers, requested, julia, selected, prepared_root=None, history_pins=(), reset_pins=()):
    if sys.version_info < (3, 11) or os.name != 'posix':
        raise RuntimeError('extended studies require Python 3.11+ on POSIX')
    papers = papers.resolve(strict=True)
    if not papers.is_dir():
        raise NotADirectoryError(papers)
    out = destination(papers, requested)
    packages = ['numpy', 'scipy']
    if 'surfacewave' in selected:
        packages.append('mpmath')
    if 'p2-pulse' in selected:
        packages.append('matplotlib')
    try:
        versions = {k: version(k) for k in packages}
    except PackageNotFoundError as exc:
        raise ValueError(f'install {exc.name} for the selected studies in {sys.executable}') from exc
    manifest = PACKAGE/'Manifest.toml'
    if not manifest.is_file():
        raise FileNotFoundError(f'no Julia manifest at {manifest}; instantiate the package environment first')
    if prepared_root is not None:
        prepared_root = prepared_root.resolve(strict=True)
        if not prepared_root.is_dir() or out.is_relative_to(prepared_root):
            raise ValueError('choose an existing --prepared-root and an output outside it')
    directories, stages = plan(selected, papers, prepared_root, history_pins, reset_pins)
    if 'p3-forces' in selected and prepared_root is not None:
        require_nominal_force_branches(prepared_root)
    for s in stages:
        if s.script is not None and not (HERE/s.script).is_file():
            raise FileNotFoundError(f'{s.name} requires the lane entrypoint {HERE / s.script}')
        for src, _ in s.copies:
            if src.is_absolute() and not src.is_file():
                raise FileNotFoundError(f'{s.name} requires the primary input {src}')
    for label in selected:
        if label == 'p2-pulse-pilot' or (label == 'p3-prepared-forecast' and prepared_root is not None):
            continue  # Only fresh histories; no paper archive consumed by these scopes.
        archive = ARCHIVES[1] if label.startswith('p2-') else ARCHIVES[2] if label.startswith('p3-') else ARCHIVES[0]
        if not (papers/archive).is_dir():
            raise FileNotFoundError(f'{label} requires the archive {papers / archive}')
    exe = shutil.which(julia)
    if not exe:
        raise FileNotFoundError(f'Julia executable not found: {julia}; use --julia PATH')
    jl = [str(Path(exe).absolute()), '--startup-file=no', '--history-file=no', '--compiled-modules=existing',
          '--project=' + str(PACKAGE)]
    env = {**os.environ, **THREADS, 'PYTHON': sys.executable, 'PYTHONDONTWRITEBYTECODE': '1',
           'JULIA_PKG_OFFLINE': 'true'}
    julia_version = subprocess.check_output([jl[0], '--version'], text=True, env=env).strip()
    git = shutil.which('git')
    head = (subprocess.check_output([git, '-C', PACKAGE, 'rev-parse', 'HEAD'], text=True).strip()
            if git and (PACKAGE/'.git').exists() else None)
    if {'p2-pulse', 'p2-pulse-pilot'} & set(selected):
        if head is None:
            raise ValueError('the pulse producer records its Git revision; use a package Git checkout')
        # Its git rev-parse must describe the source checkout, not the output filesystem.
        env['GIT_DIR'] = str(PACKAGE/'.git')
        env['GIT_WORK_TREE'] = str(PACKAGE)
    receipt = dict(schema='tps-studies/1', studies={s: STUDIES[s] for s in selected}, git_head=head,
                   package=str(PACKAGE), julia=julia_version, python=sys.version, **versions,
                   architecture=platform.machine(), threads=THREADS,
                   external_prepared_root=str(prepared_root) if prepared_root else None,
                   manifest_sha256=sha(manifest),
                   runner_sha256={n: sha(HERE/n) for n in ('reproduce.py', 'studies.py')})
    work = Path(tempfile.mkdtemp(prefix='.' + out.name + '.partial-', dir=out.parent))
    print(f'Working directory (retained on failure): {work}', file=sys.stderr, flush=True)
    for d in directories | {Path('logs'), Path('receipts')}:
        (work/d).mkdir(parents=True, exist_ok=True)
    pins = {}
    for stage in stages:
        execute(stage, work, jl, env, pins)
    # Hash each artifact once, after scoring (including reports, staged inputs and stage receipts).
    files = sorted(p for p in work.rglob('*') if p.is_file())
    manifest = work / 'artifacts.sha256'
    with manifest.open('x') as stream:
        for p in files:
            stream.write(f'{sha(p)}  {p.relative_to(work)}\n')
    receipt.update(stages_passed=[s.name for s in stages], artifacts_manifest_sha256=sha(manifest))
    publish(work, out, receipt)
    print(f'{len(stages)} stages passed for {", ".join(selected)}; {out / "receipt.json"}')
