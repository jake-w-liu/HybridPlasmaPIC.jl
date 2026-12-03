#!/usr/bin/env python3
"""Reject swapped, corrupt and incomplete prepared inputs on temporary copies of a primary-only stage."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import tomllib

from prepared_inputs import observations


def check(primary):
    _, hashes, _ = observations(primary)
    messages = {}
    for case in ('missing_completion', 'v1_completion', 'wrong_seed', 'wrong_driver',
                 'wrong_mode', 'changed_histogram', 'swapped_complete_and_histogram', 'unpaired_cutoff'):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for f in hashes:
                (root/f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(primary/f, root/f)
            branch = root/'seed744/history'
            hist = Path('histograms/tau_0160.150000.toml')
            if case == 'missing_completion':
                (branch/'complete.toml').unlink()
            elif case == 'v1_completion':
                p = branch/'complete.toml'; p.write_text(p.read_text().replace('tps_prepare_complete_v2','tps_prepare_complete_v1'))
            elif case == 'wrong_driver':
                p = root/'driver.json'; p.write_bytes(p.read_bytes()+b' ')
            elif case == 'wrong_seed':
                shutil.copyfile(root/'seed746/history/run.toml', branch/'run.toml')
            elif case == 'wrong_mode':
                shutil.copyfile(branch.parent/'reset/run.toml', branch/'run.toml')
            elif case == 'changed_histogram':
                p = branch/hist; p.write_bytes(p.read_bytes()+b'\n')
            elif case == 'unpaired_cutoff':
                # Keep each receipt internally bound and both *longitudinal*
                # cutoff observations identical, but change the full 3V/RNG fork.
                run = branch/'run.toml'; done = branch/'complete.toml'
                digest = lambda b: hashlib.sha256(b).hexdigest()
                original = run.read_bytes()
                cutoff = tomllib.loads(original.decode())['prepared_from']['checkpoint_sha256']
                foreign = tomllib.loads((root/'seed746/history/run.toml').read_text())['prepared_from']['checkpoint_sha256']
                run.write_bytes(original.replace(cutoff.encode(), foreign.encode()))
                done.write_text(done.read_text().replace(cutoff, foreign)
                                .replace(digest(original), digest(run.read_bytes())))
            elif case == 'swapped_complete_and_histogram':
                for key in [Path('complete.toml'),hist]:
                    a,b = branch/key, branch.parent/'reset'/key
                    left = a.read_bytes(); a.write_bytes(b.read_bytes()); b.write_bytes(left)
            try:
                observations(root)
            except (ValueError, FileNotFoundError) as err:
                messages[case] = str(err).replace(str(root),'<copy>')
            else:
                raise ValueError('invalid input accepted: '+case)
    return messages


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('primary',type=Path)
    print(json.dumps(check(p.parse_args().primary),indent=2))
