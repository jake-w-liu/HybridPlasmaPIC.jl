"""Check the assembled 8-case work table (no runs, fits, or input preparation)."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from primary import checked
from verify import CASES, MATRIX, check


def verify_matrix(root, path):
    with path.open() as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    check([r['case'] for r in rows] == CASES, 'incomplete or reordered work table')
    matrix = json.loads(checked(root/'exploration_next/quasilinear/fast744_fixed_work_comparison.json', MATRIX))
    nominal = float(rows[0]['work']); archive_nominal = matrix['cases'][0]['work']['additional_work']
    ratios = {}; differences = []
    for r, ar in zip(rows, matrix['cases'], strict=True):
        name = r['case']; work = float(r['work']); floor = float(r['resolution_floor'])
        ref = ar['work']['additional_work']
        check(math.isfinite(floor) and 1e-12 <= floor < 5e-12 and
              all(math.isfinite(float(r[k])) for k in ['work','field_Ehat','field_energy','corner_work','integrated_field_energy_right_endpoint']) and
              float(r['field_energy']) >= 0 and float(r['integrated_field_energy_right_endpoint']) > 0 and
              math.isclose(float(r['field_Ehat']), ar['work']['final_additional_field'], rel_tol=2e-5, abs_tol=3e-10) and
              math.isclose(float(r['field_energy']), ar['work']['final_wave_energy'], rel_tol=1e-4, abs_tol=1e-30),
              f'{name}: invalid physical record')
        if name == 'positive_reset':
            check(r['change_percent'] == r['post_corner_work_fraction'] == 'unresolved' and
                  r['resolved'] == 'false' and abs(work) < floor and abs(ref) < 1e-12, 'unresolved control projected as a ratio')
            continue
        ratio = work/nominal; ratios[name] = ratio
        check(r['resolved'] == 'true' and abs(work) > 100*floor and
              math.isclose(work,ref,rel_tol=2e-6,abs_tol=2e-13) and
              math.isclose(float(r['change_percent']), 100*(ratio-1), abs_tol=3e-13) and
              abs(ratio - ref/archive_nominal) < 2e-6, f'{name}: incorrect comparison')
        check(math.isclose(float(r['post_corner_work_fraction']), 1-float(r['corner_work'])/work, abs_tol=3e-13),
              f'{name}: incorrect corner partition')
        differences.append(abs(ratio - ref/archive_nominal))
    ref, twice = rows[0], rows[4]
    exposure = float(twice['integrated_field_energy_right_endpoint'])/float(ref['integrated_field_energy_right_endpoint'])
    post = 1-(float(twice['corner_work'])-float(ref['corner_work']))/(float(twice['work'])-nominal)
    # Independent trapezoid of archived field energies (not the native
    # every-step right-endpoint integral). No fitted growth or waveform.
    archive_exposure = []; corner_work = []
    for i in (0,4):
        c = matrix['cases'][i]
        trace = json.loads(checked(root/c['output'], c['raw_sha256']))
        tr = trace['trajectory']; conf = trace['configuration']
        t = [conf['seed_time'], *[a['time_collision_units'] for a in tr]]
        energy = [c['initial_electric_energy'], *[a['wave_energy'] for a in tr]]
        archive_exposure.append(float(np.trapezoid(energy, t)/conf['nu_ratio']))
        knots = [a['additional_work_direct_integral'] for a in tr if a['time_collision_units']==160.15]
        check(len(knots)==1, 'missing archived source corner'); corner_work.append(knots[0])
    ar_ratio = archive_exposure[1]/archive_exposure[0]
    ar_post = 1-(corner_work[1]-corner_work[0])/(matrix['cases'][4]['work']['additional_work']-archive_nominal)
    check(0 < post <= 1 and math.isclose(post, ar_post, abs_tol=2e-6) and
          math.isclose(exposure, ar_ratio, rel_tol=.004), 'exposure or corner partition mismatch')
    return dict(work_ratios=ratios, max_absolute_ratio_discrepancy=max(differences),
                max_numerical_fractional_change=max(abs(ratios[k]-1) for k in ['time','grid','harmonics']),
                doubled_diffusion_exposure_ratio_right_endpoint=exposure, archive_exposure_ratio_saved_trapezoid=ar_ratio,
                fraction_of_work_increase_after_corner=post, archive_fraction_after_corner=ar_post,
                reset='below resolution; no numerical ratio')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('table',type=Path)
    a=p.parse_args(); print(json.dumps(verify_matrix(a.root,a.table),indent=2,allow_nan=False))
