"""Explicit first-step *prefix* check; never an endpoint or panel verification."""
import argparse
import json
from pathlib import Path
import tomllib

import numpy as np
from primary import checked
from verify import MATRIX, CASES, table, check


def verify_prefix(root, run):
    st=tomllib.loads((run/'status.toml').read_text());config=tomllib.loads((run/'run.toml').read_text())
    check(st['status']=='step_limit' and st['step']==1 and st['tau']<st['endpoint'],'expected one explicitly bounded step')
    matrix=json.loads(checked(root/'exploration_next/quasilinear/fast744_fixed_work_comparison.json',MATRIX))
    c=matrix['cases'][CASES.index(config['case'])]; raw=json.loads(checked(root/c['output'],c['raw_sha256']))
    row=raw['trajectory'][0]; ours=table(run/'history.tsv');E=np.fromfile(run/'field.bin',dtype=complex)
    expected=np.array(row['mode_field_abs'])*np.exp(1j*np.array(row['mode_field_phase']))
    check(len(ours)==1 and E.shape==expected.shape and st['tau']==row['time_collision_units'],'incorrect physical interval/grid')
    err=max(abs(E-expected));werr=abs(ours['extra'][0]-row['additional_work_direct_integral']);jerr=abs(ours['J'][0]-row['current'])
    check(err<2e-15 and werr<5e-19 and jerr<5e-14 and st['max_energy_error']<5e-14, 'first step mismatch')
    return dict(scope='one Radau step, NOT the endpoint',case=config['case'],tau=st['tau'],max_abs_E=err,abs_direct_work_error=werr,abs_current_error=jerr)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('runs',nargs='+',type=Path)
    a=p.parse_args();print(json.dumps([verify_prefix(a.root,r) for r in a.runs],indent=2,allow_nan=False))
