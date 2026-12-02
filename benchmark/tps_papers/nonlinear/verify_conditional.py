"""Check the *conditional comparison*, including all three force quadratures."""
import argparse
import json
from pathlib import Path
import tomllib

import numpy as np
from primary import checked
from verify import MATRIX, check


def check_conditional(root, path):
    report=tomllib.loads(path.read_text())
    archive=json.loads(checked(root/'exploration_next/quasilinear/fast744_fixed_work_comparison.json',MATRIX))['cases'][0]['work']
    check(report['interval']==archive['interval'] and 'conditional' in report['scope'], 'wrong conditional comparison')
    relative={}
    for i,(native,ref) in enumerate(zip(report['integrals'],archive['conditional_baseline_integrals'],strict=True)):
        check(native['h']==ref['conditional_collision_step'],'wrong conditional h')
        for k,b in [('total','total_noninertial_work'),('escape_bath','escape_and_bath_work'),('collision','Coulomb_work')]:
            relative[f'h_{i}_{k}']=abs(native[k]/ref[b]-1)
    for k,b in [('work_over_noninertial','additional_work_over_full_window_noninertial_work'),
                ('work_over_total','additional_work_over_full_window_total_reference_work'),
                ('field_over_baseline','final_additional_field_over_baseline')]:
        relative[k]=abs(report[k]/archive[b]-1)
    print(json.dumps(relative,indent=2,allow_nan=False))
    check(all(np.isfinite(x) and x<5e-6 for x in relative.values()),'conditional full-interval discrepancy')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('report',type=Path)
    a=p.parse_args();check_conditional(a.root,a.report)
