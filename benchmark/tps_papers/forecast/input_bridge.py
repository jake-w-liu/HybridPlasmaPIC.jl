#!/usr/bin/env python3
"""Decode hash-pinned primary measurements; `initial` never reads a future snapshot or manifest."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'onset'))
from primary_inputs import DRIVER, checked, emit_driver, emit_observation, field

INITIAL = {
    's744_tau_0160.11250': 'efbed747eab2656d7a9841e6874b9c1d59a91fd9c31ba77f8e39de090718244f',
    's746_tau_0160.11250': '7da2fe877fced31fb9ac3468c065a3e8a0d96091220fdd2d4988eda0cd224c7b',
    's747_tau_0160.11250': '4cd7ecdf1b8b7abfc95c92cf9fc06576c63a3a7eeecdf92846097fbac7debc2b',
}
MANIFEST = 'c25c52e0a672fb246de6e68720e9dcae3e3c55d7423389f0c7fc34a37eb9cb54'


def main(directory, mode):
    records = INITIAL
    if mode == 'observed':
        records = {Path(r['file']).stem: r['sha256'] for r in
                   json.loads(checked(directory/'onset/manifest.json', MANIFEST))['records']}
        if len(records) != 18 or any(records.get(k) != v for k, v in INITIAL.items()):
            raise ValueError('wrong observer manifest')
    print('[input_sha256]')
    field('"driver.json"', DRIVER)
    for name, digest in records.items():
        field(f'"onset/{name}.npz"', digest)
    emit_driver(json.loads(checked(directory/'driver.json', DRIVER)))
    for name, digest in records.items():
        emit_observation(name, checked(directory/'onset'/f'{name}.npz', digest), covariance=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['initial', 'observed'])
    p.add_argument('directory', type=Path, help='directory containing driver.json and onset/')
    args = p.parse_args()
    main(args.directory, args.mode)
