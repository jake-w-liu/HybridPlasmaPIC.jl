"""Orchestration tests, not substitutes for a lane's numerical comparisons."""
import contextlib
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import reproduce
import run_io
import studies


def cli(*args):
    env = {**os.environ, **studies.THREADS, 'PYTHONDONTWRITEBYTECODE': '1'}
    return subprocess.run([sys.executable, '-B', str(studies.HERE/'reproduce.py'), *map(str, args)],
                          capture_output=True, text=True, env=env)


class Plans(unittest.TestCase):
    def test_default_dispatch(self):
        for args, refine in [([], False), (['--refine'], True)]:
            with self.subTest(args=args), patch.object(reproduce, 'run') as old, patch.object(studies, 'run_studies') as ext:
                reproduce.main(['archive', 'out', '--julia', 'my-julia', *args])
                old.assert_called_once_with(Path('archive'), Path('out'), 'my-julia', refine)
                ext.assert_not_called()

    def test_every_selection_finishes_generation_before_scoring(self):
        papers = Path('/papers')
        for selected in [[s] for s in studies.STUDIES] + [list(studies.STUDIES)]:
            with self.subTest(selected=selected):
                _, jobs = studies.plan(selected, papers)
                self.assertEqual(len({j.name for j in jobs}), len(jobs))
                phases = [j.phase for j in jobs]
                self.assertIn('generate', phases)
                self.assertEqual(set(phases[phases.index('score'):]), {'score'})
                for j in jobs:
                    if j.phase == 'generate':
                        self.assertFalse(any(str(papers) in str(arg) for arg in j.args), j)

    def test_native_modes_and_conditional_are_different_experiments(self):
        def jobs(*sel):
            return studies.plan(sel, Path('/papers'))[1]
        native = jobs('p2-modes')
        cells = {j.args[-3:] for j in native if j.script == 'p2modes/native.jl'}
        self.assertEqual(cells, {(g, p, k) for g in ['coarse', 'fine'] for p in [-1, 1] for k in ['em', 'es']})
        self.assertFalse(any('conditional' in str(j.script) for j in native))
        conditional = jobs('p2-conditional')
        self.assertEqual([j.args[-3:] for j in conditional if j.script == 'p2modes/native.jl'],
                         [('coarse', -1, 'em'), ('coarse', 1, 'em')])
        self.assertTrue(all(j.phase == 'score' for j in conditional if 'conditional' in str(j.script)))
        self.assertEqual(len([j for j in jobs('p2-conditional', 'p2-modes') if j.script == 'p2modes/native.jl']), 8)
        for name, kind in [('p2-corner', 'corner'), ('p2-census', 'full')]:
            j, = [j for j in jobs(name) if j.script == 'p2modes/census.jl']
            self.assertEqual(j.args[-1], kind)
            self.assertNotIn('conditional', str(j.args))

    def test_integrated_oracles_run_only_after_their_generation(self):
        verifiers = ('p2modes/verify_full_census.py', 'p2modes/verify_power.py',
                     'nonlinear/verify_rates.py', 'nonlinear/verify_matrix.py')
        selected = ['p2-census', 'p2-corner', 'p2-modes', 'p3-nonlinear-matrix']
        with tempfile.TemporaryDirectory() as tmp, patch.object(studies, 'HERE', Path(tmp)):
            # Removing a scorer must not silently shorten a selected plan.
            self.assertFalse({'p2-census', 'p2-modes', 'p3-nonlinear-matrix'} & studies.available_studies().keys())
            jobs = studies.plan(selected, Path('/papers'))[1]
            check = [[j for j in jobs if j.script == script] for script in verifiers]
            self.assertEqual(list(map(len, check)), [1, 2, 8, 1]); self.assertEqual(check[0][0].args[1], 'p2-census')
            self.assertEqual(check[3][0].args, (Path('/papers/priority3_complete'), Path('nonlinear/work_table.tsv')))
            self.assertLess(next(i for i, j in enumerate(jobs) if j.name == 'work-table'), jobs.index(check[3][0]))
            self.assertFalse(any(j.script == verifiers[3] for j in studies.plan(['p3-nonlinear'], Path('/papers'))[1]))
            self.assertTrue(all(j.phase == 'score' for group in check for j in group))
            self.assertEqual({j.args[-1] for j in check[1]}, {Path('logs/budget-' + g + '.out') for g in ('coarse', 'fine')})

    def test_fresh_pulse_does_not_read_mode_or_archive_to_evolve_or_extract(self):
        _, pilot = studies.plan(['p2-pulse-pilot'], Path('/papers'))
        self.assertFalse(any(j.script.startswith('p2modes/') for j in pilot))
        _, combined = studies.plan(['p2-pulse', 'p2-modes'], Path('/papers'))
        blind = [j for j in combined if j.script in ('p2pulse/evolve.jl', 'p2pulse/extract.jl')]
        self.assertEqual([j.args[:4] for j in blind if j.script.endswith('evolve.jl')],
                         [('paper', 'on', '0.5', 600), ('paper', 'off', '0.5', 500)])
        self.assertLess(combined.index(blind[-1]), next(i for i, j in enumerate(combined) if j.script == 'p2modes/native.jl'))
        for j in blind:
            self.assertEqual(j.phase, 'generate')
            self.assertFalse(any('native' in str(a) or '/papers' in str(a) for a in j.args))
        match, = [j for j in combined if j.script == 'p2pulse/compare.jl']
        self.assertEqual(match.phase, 'score')
        self.assertEqual(match.args[1:3], (Path('native/coarse_-1_em/open'), Path('native/coarse_1_em/open')))

    def test_hide_missing_lane_contracts(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(studies, 'HERE', Path(tmp)):
            missing = set(studies.ADAPTERS)
            self.assertFalse(missing & studies.available_studies().keys())
            self.assertIn('p2-conditional', studies.available_studies())
            for f in studies.PULSE:
                p = Path(tmp)/f; p.parent.mkdir(parents=True, exist_ok=True); p.touch()
            self.assertIn('p2-pulse-pilot', studies.available_studies())
            self.assertNotIn('p2-pulse', studies.available_studies())

    def test_forecast_cohort_separates_projections_and_pins(self):
        study, papers, bound = 'p3-prepared-forecast', Path('/papers'), Path('/trusted')
        pins = [(str(s), str(i)*64) for i, s in enumerate((744, 746, 747), 1)]
        for bad in ([], pins[:2], pins + pins[:1], pins[:2] + [('747', 'BAD')]):
            with self.assertRaisesRegex(ValueError, '--history-pin'):
                studies.plan([study], papers, bound, bad)
        _, external = studies.plan([study], papers, bound, pins)
        self.assertFalse(any(j.script == 'prepare/generate.jl' for j in external))
        self.assertEqual([j.args[:3] for j in external if j.phase == 'primary'],
                         [('initial', int(s), digest) for s, digest in pins])
        self.assertEqual([j.args[:3] for j in external if j.script == 'forecast/project_fresh.jl' and j.phase == 'score'],
                         [('observed', int(s), digest) for s, digest in pins])
        gen = [j for j in external if j.phase == 'generate']
        self.assertEqual(len(gen), 3)
        for j in gen:
            self.assertEqual(j.args[0], '--fresh'); self.assertEqual(j.args[2].name, 'initial')
            self.assertNotIn(str(bound), str(j.args))
        self.assertEqual(external[-1].script, 'forecast/verify_fresh.py')
        self.assertEqual(external[-1].args.count('--case'), 3)
        _, own = studies.plan([study], papers)
        self.assertEqual([j.args[0] for j in own if j.script == 'prepare/generate.jl'], ['prepare', 'branch'] * 3)
        _, combined = studies.plan([study, 'p3-field'], papers)
        self.assertEqual([j.args[0] for j in combined if j.script == 'prepare/generate.jl'], ['all', 'all', 'prepare', 'branch'])
        for jobs in (own, combined):
            sealed = {p for j in jobs for p in j.seals}
            self.assertEqual(sealed, {Path(f'prepared/seed{s}/history/complete.toml') for s, _ in pins})
            self.assertTrue(all(j.args[2].path in sealed for j in jobs if j.script == 'forecast/project_fresh.jl'))

    def test_wave_seed_closes_the_driver_and_two_marginals_before_seed_check(self):
        study, papers, root = 'p3-prepared-wave-seed', Path('/papers'), Path('/runs')
        h, r = [('744', 'a' * 64)], [('744', 'b' * 64)]
        for bad in ([], [('746', 'b' * 64)], r + r):
            with self.assertRaisesRegex(ValueError, '--reset-pin'):
                studies.plan([study], papers, root, h, bad)
        _, jobs = studies.plan([study], papers, root, h, r)
        seed, = [j for j in jobs if j.phase == 'generate']
        self.assertEqual(seed.args, (Path('primary/wave-driver'), Path('primary/wave-branches'),
                                     h[0][1], r[0][1], Path('prepared-wave/pair')))
        copies = {str(dst) for j in jobs for _, dst in j.copies}
        want = {f'primary/wave-branches/seed744/{m}/{n}' for m in ('history', 'reset')
                for n in ('run.toml', 'complete.toml', 'histograms/tau_0160.112500.toml')}
        self.assertEqual(copies - want, {'primary/wave-driver/exploration_next/mirror/r016_fall_sensitivity/cut160_fall0.15.json'})
        self.assertTrue(want <= copies)
        self.assertEqual(jobs[-1].args[3].path, seed.seals[0]); self.assertEqual(jobs[-1].args[1], root)
        _, local = studies.plan([study], papers)
        producer, = [j for j in local if j.script == 'prepare/generate.jl']
        self.assertEqual(producer.args[3:], (744, 200000))
        local_seed, = [j for j in local if j.name == 'wave-seed']
        self.assertEqual(tuple(a.path for a in local_seed.args[2:4]), producer.seals)
        _, both = studies.plan([study, 'p3-prepared-forecast'], papers)
        self.assertEqual([j.args[0] for j in both if j.script == 'prepare/generate.jl'], ['all', 'prepare', 'branch', 'prepare', 'branch'])

    def test_wave_endpoints_precede_force_measurement_and_seal_every_report(self):
        for extra in [[], ['p3-prepared-wave-seed', 'p3-field', 'p3-forces']]:
            selected = ['p3-prepared-wave', *extra]
            _, jobs = studies.plan(selected, Path('/papers'), Path('/runs'), [('744', 'a'*64)], [('744', 'b'*64)])
            self.assertEqual(sum(j.name == 'wave-seed' for j in jobs), 1)
            waves = [j for j in jobs if j.script == 'prepared_wave/run.jl']
            forces = [j for j in jobs if j.script == 'prepare/force.jl']
            self.assertEqual(len(waves), 2); self.assertEqual(len(forces), 4 if extra else 2)
            self.assertLess(jobs.index(waves[-1]), jobs.index(forces[0]))
            prior = set()
            for j in jobs:
                for arg in j.args:
                    if isinstance(arg, studies.ProducerPin):
                        self.assertIn(arg.path, prior, j.name)
                prior.update(j.seals)
            closure, = [j for j in jobs if j.name == 'wave-force-closure']
            self.assertEqual(closure.phase, 'score'); self.assertEqual(len(closure.copies), 18)
            for s, _ in closure.copies:
                self.assertIn('seed744/', str(s)); self.assertNotIn('tau_0160.150000.toml', str(s))
            for mode, wave in zip(('history', 'reset'), waves):
                self.assertEqual(wave.args, (Path('prepared-wave/pair'), studies.ProducerPin(Path('prepared-wave/pair/pair.toml')),
                                            mode, Path('prepared-wave')/mode))
                self.assertEqual(wave.seals, (wave.args[-1]/'complete.toml',))
                score, = [j for j in jobs if j.name == 'wave-check-' + mode]
                self.assertEqual(score.phase, 'score'); self.assertEqual(score.script, 'prepared_wave/verify_wave.py')
                self.assertEqual(score.args[6], studies.ProducerPin(wave.seals[0]))

    def test_forces_use_the_right_prepared_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for s in (744, 746):
                for m in ('history', 'reset'):
                    d = root/f'seed{s}'/m; d.mkdir(parents=True)
                    (d/'run.toml').write_text(f'seed={s}\nmode="{m}"\nnref=200000\ndt_max=0.0025\n')
            studies.require_nominal_force_branches(root)
            p = root/'seed744/history/run.toml'
            p.write_bytes((root/'seed746/history/run.toml').read_bytes())
            with self.assertRaisesRegex(ValueError, 'seed 744 history'):
                studies.require_nominal_force_branches(root)
            _, jobs = studies.plan(['p3-forces'], Path('/papers'), root)
            self.assertEqual(len([j for j in jobs if j.script == 'prepare/force.jl']), 4)
            self.assertTrue(all(j.args[0] == Path('primary/drivers') for j in jobs if j.phase == 'generate'))
            self.assertFalse(any(j.script == 'prepare/generate.jl' for j in jobs))

    def test_prepared_field_inputs_hide_pole_and_archive_comparisons(self):
        papers, prepared = Path('/papers'), Path('/trusted')
        _, jobs = studies.plan(['p3-field'], papers, prepared)
        files = {dst.relative_to('primary/field') for j in jobs for _, dst in j.copies}
        want = {Path('driver.json')} | {Path(f'seed{s}/{m}/{k}') for s in (744, 746) for m in ['history', 'reset']
                                        for k in ['run.toml', 'complete.toml', 'histograms/tau_0160.150000.toml']}
        self.assertEqual(files, want)
        gens = [j for j in jobs if j.phase == 'generate']
        self.assertEqual([j.args[-2:] for j in gens], [('0.1', '4'), ('0.05', '4'), ('0.1', '8')])
        self.assertTrue(all(j.args[:2] == ('--prepared', Path('primary/field')) for j in gens))
        self.assertEqual(jobs[-1].args[:3], (Path('primary/field'), prepared, papers/studies.ARCHIVES[2]/'kinetic_transition/compact_inputs'))
        _, alongside = studies.plan(['p3-field', 'p3-controls', 'p3-prepare'], papers)
        self.assertEqual(sum(j.script == 'prepare/generate.jl' for j in alongside), 2)
        for selected in [['p3-forecast'], ['p3-field', 'p3-prepare']]:
            with self.assertRaisesRegex(ValueError, '--prepared-root'):
                studies.plan(selected, papers, prepared)

    def test_costly_controls_are_explicit(self):
        def with_script(sel, script):
            return [j for j in studies.plan([sel], Path('/papers'))[1] if j.script == script]
        self.assertEqual(len(with_script('p3-nonlinear', 'nonlinear/generate.jl')), 3)
        self.assertEqual(len(with_script('p3-nonlinear-matrix', 'nonlinear/generate.jl')), 8)
        self.assertFalse(with_script('p3-nonlinear', 'nonlinear/work_table.jl'))
        self.assertFalse(with_script('p3-prepare', 'prepare/controls.jl'))
        sweeps = with_script('p3-controls', 'prepare/bootstrap.jl')
        self.assertEqual({j.args[-2:] for j in sweeps}, {(200, s+d) for s in (744000, 746000) for d in (150, 250)})


class RunIdentity(unittest.TestCase):
    def test_julia_selects_the_receipted_manifest(self):
        exe = os.environ.get('TPS_TEST_JULIA', 'julia')
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp); (t/'Project.toml').write_text('[deps]\n')
            jl = [exe, '--startup-file=no', '--history-file=no', '--project=' + str(t)]
            env = {**os.environ, **run_io.THREADS}
            minor = subprocess.check_output([*jl, '-e', 'print(VERSION.major, ".", VERSION.minor)'], env=env, text=True)
            generic = t/'Manifest.toml'; specific = t/f'Manifest-v{minor}.toml'
            envbytes = 'manifest_format = "2.0"\n'
            specific.write_text(envbytes + '# selected\n')
            generic.write_text(envbytes + '# other\n')
            for expected in (specific, specific, generic):
                version, path, digest = run_io.julia_environment(jl, env)
                self.assertIn(minor, version); self.assertEqual(path, expected)
                self.assertEqual(digest, studies.sha(expected))
                if generic.exists() and specific.exists():
                    generic.unlink()
                elif specific.exists():
                    specific.unlink(); generic.write_text(envbytes)
            generic.unlink()
            with self.assertRaisesRegex(FileNotFoundError, 'instantiate'):
                run_io.julia_environment(jl, env)

    def test_manifest_drift_prevents_a_study_receipt(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            t = Path(tmp).resolve(); papers = t/'papers'; (papers/studies.ARCHIVES[0]).mkdir(parents=True)
            manifests = [('julia', t/'M.toml', 'a'*64), ('julia', t/'M.toml', 'b'*64)]
            with patch.object(studies, 'plan', return_value=(set(), [])), \
                    patch.object(studies, 'julia_environment', side_effect=manifests):
                with self.assertRaisesRegex(RuntimeError, 'changed during'):
                    studies.run_studies(papers, t/'out', sys.executable, ['layer'])
            self.assertFalse((t/'out').exists())
            work, = t.glob('.out.partial-*')
            self.assertFalse((work/'receipt.json').exists())

    def test_competing_publishers_keep_one_whole_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp); out = t/'out'; start = threading.Barrier(2)
            def attempt(n):
                work = t/n; work.mkdir(); (work/'content').write_text(n); start.wait(timeout=10)
                try:
                    studies.publish(work, out, {'tree': n})
                except FileExistsError:
                    return None
                return n
            with ThreadPoolExecutor(max_workers=2) as pool:
                winner, = [w for w in pool.map(attempt, ('a', 'b')) if w is not None]
            self.assertEqual((out/'content').read_text(), winner)
            self.assertEqual(json.loads((out/'receipt.json').read_bytes()), {'tree': winner})
            loser = t/('a' if winner == 'b' else 'b'); self.assertEqual(list(loser.iterdir()), [loser/'content'])

    def test_directory_failure_and_unsupported_os_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp); work = t/'work'; work.mkdir(); (t/'target').mkdir()
            link = t/'new'; link.symlink_to(t/'target', target_is_directory=True)
            with self.assertRaises(OSError):
                run_io.publish_directory(work, link)
            self.assertTrue(link.is_symlink()); self.assertTrue(work.is_dir()); self.assertEqual(list((t/'target').iterdir()), [])
            link.unlink()
            with patch.object(run_io.sys, 'platform', 'other-posix'), self.assertRaisesRegex(OSError, 'exclusive'):
                run_io.publish_directory(work, link)
            self.assertFalse(link.exists()); self.assertTrue(work.is_dir())
            with patch.object(studies, 'publish_directory', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                studies.publish(work, link, {})
            self.assertEqual(list(work.iterdir()), []); self.assertFalse(link.exists())


class CommandLine(unittest.TestCase):
    def test_module_entrypoint_with_sibling_imports(self):
        env = {**os.environ, **studies.THREADS, 'PYTHONDONTWRITEBYTECODE': '1'}
        mod = subprocess.run([sys.executable, '-B', '-m', 'benchmark.tps_papers.reproduce', '--help'],
                             cwd=studies.PACKAGE, capture_output=True, text=True, env=env)
        self.assertEqual(mod.returncode, 0, mod.stderr)
        # argparse on Python 3.14 names the -m invocation in the usage line.
        heading = 'Extended studies in this checkout:'
        self.assertIn(heading, mod.stdout)
        self.assertEqual(mod.stdout.split(heading)[1], cli('--help').stdout.split(heading)[1])
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp); (t/'papers').mkdir()
            mod = subprocess.run([sys.executable, '-B', '-m', 'benchmark.tps_papers.reproduce',
                                  str(t/'papers'), str(t/'new'), '--study', 'p3-prepare'],
                                 cwd=studies.PACKAGE, capture_output=True, text=True, env=env)
            self.assertEqual(mod.returncode, 1)
            self.assertIn('requires the primary input', mod.stderr)
            self.assertNotIn('ModuleNotFoundError', mod.stderr)

    def test_parser_errors(self):
        for args, why in [(['--study', 'unknown'], 'invalid choice'),
                          (['--study', 'layer', '--refine'], 'not allowed'),
                          (['--study', 'layer', '--study', 'layer'], 'only once')]:
            r = cli('/missing', '/absent', *args)
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn(why, r.stderr)

    def test_preflight_and_unsafe_destinations(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp).resolve()
            papers = t/'papers'
            archive = t/'relocated-surface'
            papers.mkdir(); archive.mkdir()
            (papers/studies.ARCHIVES[0]).symlink_to(archive, target_is_directory=True)
            taken = t/'taken'
            taken.mkdir(); inode = taken.stat().st_ino
            link = t/'link'
            link.symlink_to(t/'absent')
            for out, why in [(taken, 'new directory'), (link, 'new directory'),
                             (t/'missing/new', 'missing'), (archive/'new', 'outside'),
                             (papers/'new', 'outside'), (studies.HERE/'new', 'outside'),
                             (t/'free', 'Julia executable not found')]:
                r = cli(papers, out, '--study', 'layer', '--julia', t/'no-julia')
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(why, r.stderr)
                self.assertNotIn('Traceback', r.stderr)
            self.assertTrue(link.is_symlink())
            self.assertEqual(inode, taken.stat().st_ino)
            self.assertFalse(list(t.glob('.*.partial-*')))
            self.assertFalse((archive/'new').exists())
            self.assertFalse((studies.HERE/'new').exists())

    def test_only_t0_reaches_forecast_and_scorer_failure_never_publishes(self):
        # Probe the actual process boundary. Never fake a successful scientific check:
        # this scorer deliberately rejects a held-out file after predictions are written.
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp).resolve()
            papers = t/'papers'
            compact = papers/studies.ARCHIVES[2]/'kinetic_transition/compact_inputs'
            (compact/'onset').mkdir(parents=True)
            initial = {'driver.json', *(f'onset/s{s}_tau_0160.11250.npz' for s in (744, 746, 747))}
            for n in initial:
                (compact/n).write_text(n)
            future = 'onset/s744_tau_0160.12500.npz'
            (compact/future).write_text('held-out')
            exe = t/'probe'
            manifest = t/'Manifest-v1.12.toml'; manifest.write_text('# stage argument probe\n')
            exe.write_text(f'''#!{sys.executable}
import json, os, pathlib, sys
P = pathlib.Path
if '-e' in sys.argv:
    print('stage argument probe' + chr(0) + {str(manifest)!r}, end=''); sys.exit()
entry, inp, out = sys.argv[-3:]
if P(entry).name == 'generate.jl':
    p = P(inp)
    files = sorted(str(f.relative_to(p)) for f in p.rglob('*') if f.is_file())
    P(out).mkdir(); (P(out)/'seen.json').write_text(json.dumps([files, os.environ['OPENBLAS_NUM_THREADS']]))
    print('generator finished'); sys.exit()
assert P(entry).name == 'observed.jl' and (P(inp)/{future!r}).read_text() == 'held-out'
print('scoring rejected the held-out file', file=sys.stderr); sys.exit(23)
''')
            exe.chmod(0o700)
            out = t/'result'
            r = cli(papers, out, '--study', 'p3-forecast', '--julia', exe)
            self.assertEqual(r.returncode, 1, r.stderr)
            self.assertIn('later-observations exited 23', r.stderr)
            self.assertFalse(out.exists())
            work, = list(t.glob('.result.partial-*'))
            self.assertFalse((work/'receipt.json').exists())
            self.assertEqual(json.loads((work/'forecast/seen.json').read_text()), [sorted(initial), '1'])
            receipts = {p.stem: json.loads(p.read_text()) for p in (work/'receipts').glob('*.json')}
            self.assertEqual(set(receipts), {'forecast-initial', 'forecast', 'later-observations'})
            self.assertEqual({f['file'] for f in receipts['forecast-initial']['files']},
                             {'primary/forecast/' + n for n in initial})
            self.assertEqual(receipts['forecast']['status'], 'passed')
            self.assertEqual(receipts['later-observations']['exit_code'], 23)
            self.assertNotEqual(receipts['later-observations']['status'], 'passed')
            self.assertIn('rejected', (work/receipts['later-observations']['stderr']).read_text())
            # Missing one initial state must fail before starting a child or reserving an output.
            (compact/'onset/s747_tau_0160.11250.npz').unlink()
            r = cli(papers, t/'missing-input', '--study', 'p3-forecast', '--julia', exe)
            self.assertIn('requires the primary input', r.stderr)
            self.assertNotEqual(r.returncode, 0)
            self.assertFalse(list(t.glob('.missing-input.partial-*')))

    def test_partial_census_cannot_pass_as_a_full_count(self):
        _, jobs = studies.plan(['p2-census'], Path('/papers'))
        sweep, = [j for j in jobs if j.script == 'p2modes/census.jl']
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            t = Path(tmp); marker = t/sweep.completion
            (t/'logs').mkdir(); (t/'receipts').mkdir(); marker.parent.mkdir()
            (marker.parent/'node_1.toml').write_text('lambda = [0.024, 0.8]')
            for content, failure in [(None, FileNotFoundError), ('complete = false', ValueError)]:
                if content:
                    marker.write_text(content)
                # Child returns zero but supplies only a partial or negative completion.
                with self.assertRaises(failure):
                    studies.execute(sweep, t, ['/usr/bin/true'], {}, {})
                self.assertEqual(json.loads((t/'receipts/p2-census.json').read_text())['status'], 'incomplete')
                for p in (t/'logs').iterdir():
                    p.unlink()

    def test_receipt_pin_is_taken_at_production_not_reread_from_changed_bytes(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            t = Path(tmp); (t/'logs').mkdir(); (t/'receipts').mkdir(); pins = {}
            program = t/'write.py'; marker = Path('complete.toml')
            program.write_text("from pathlib import Path\nPath('complete.toml').write_text('original')\n")
            producer = studies.Stage('produce', 'generate', str(program), seals=(marker,))
            studies.execute(producer, t, [], {}, pins)
            bound = json.loads((t/'receipts/produce.json').read_text())['bound_sha256'][str(marker)]
            self.assertEqual(bound, studies.sha(t/marker))
            (t/marker).write_text('changed')
            program.write_text('import sys\nprint(sys.argv[1])\n')
            project = studies.Stage('project', 'primary', str(program), (studies.ProducerPin(marker),))
            studies.execute(project, t, [], {}, pins)
            self.assertEqual((t/'logs/project.out').read_text().strip(), bound)
            self.assertNotEqual(bound, studies.sha(t/marker))

    def test_receipt_failure_never_reserves_the_final_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp); work = t/'partial'; work.mkdir()
            with self.assertRaises(ValueError):
                studies.publish(work, t/'final', {'nonfinite': float('nan')})
            self.assertFalse((t/'final').exists()); self.assertFalse((work/'receipt.json').exists())

    def test_no_replace_on_late_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            work, out = t/'work', t/'out'
            work.mkdir(); out.mkdir(); inode = out.stat().st_ino
            with self.assertRaises(FileExistsError):
                studies.publish(work, out, {'stages_passed': ['one']})
            self.assertEqual(inode, out.stat().st_ino)
            self.assertFalse((work/'receipt.json').exists())
            self.assertEqual(list(out.iterdir()), [])
            out.rmdir(); studies.publish(work, out, {'stages_passed': ['one']})
            self.assertEqual(json.loads((out/'receipt.json').read_text()), {'stages_passed': ['one']})
            self.assertFalse(work.exists())


if __name__ == '__main__':
    unittest.main()
