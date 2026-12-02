"""Check native endpoint slope contributions, not a time-integrated balance."""
import argparse
import io
import json
from pathlib import Path
import tomllib

import numpy as np

from primary import checked
from verify import BUNDLE, check, table

REPORT = '769a26a53dff4dfa7653647058b5491cfc359b1b8f9e96750f041af809661af7'


def verify_rates(root, run, panels):
    c = tomllib.loads((run/'run.toml').read_text()); st = tomllib.loads((run/'status.toml').read_text())
    check(st['status'] == 'completed' and st['tau'] == c['stop'] == 160.155 and
          st['input_sha256'] == c['input_sha256'] and st['code_sha256'] == c['code_sha256'], 'not a matching complete state')
    name = c['case']; key = 'half_seed' if name == 'half_amplitude' else name
    report = json.loads(checked(root/'kinetic_transition/paper/figures_fast/phase_space_report.json', REPORT))
    z = np.load(io.BytesIO(checked(root/'kinetic_transition/compact_inputs/phase_space/inputs.npz', BUNDLE)), allow_pickle=False)
    get = lambda col: z[key+'__'+col]
    data = table(panels/'slope_rates.tsv'); v = get('e_v'); h = np.median(np.diff(v))
    check(np.array_equal(v, data['w']) and len(v) >= 6, 'different velocity nodes')
    # Apply nested gradients to the held-out physical arrays. Two points at
    # each edge of this archive slice have no stencil support; skip them.
    corr = 2*np.real(np.einsum('h,hv->v', get('E_code').conj(), get('e_modes_code')))
    diff = get('e_f')-get('e_reference'); D = c['D'][0]
    wave = np.gradient(np.gradient(corr,h),h)[2:-2]
    collision = (D*np.gradient(np.diff(diff,n=2)/h**2,h))[1:-1]
    phase = report['phase_speed']; ref = report['cases'][key]['endpoint_slope_rate']
    # The small absolute floors reflect cancellation when applying D1*D2 to
    # the difference of two O(1) float64 means; do not interpret a rate ratio
    # if the underlying rate does not exceed that error scale.
    floors = {'wave_correlation': 1e-20, 'diffusion': 64*np.finfo(float).eps * D*max(abs(get('e_reference')))/h**3}
    result = {'case':name, 'comparison_velocity':phase, 'scope':'two instantaneous terms; not a total rate or an integrated balance'}
    for col, expected in [('wave_correlation',wave),('diffusion',collision)]:
        actual = data[col][2:-2]; err = float(max(abs(actual-expected))); peak = float(max(abs(expected)))
        value = float(np.interp(phase,v,data[col])); floor = float(floors[col]); target = ref[col]
        check(np.isfinite(actual).all() and err <= floor+2e-5*peak and abs(value-target) <= floor+2e-5*abs(target), 'slope rate mismatch: '+col)
        result[col] = dict(native_at_phase=value, archive_at_phase=target, max_slice_error=err, archive_peak=peak, abs_floor=floor)
    a = result['wave_correlation']['native_at_phase']; b = result['diffusion']['native_at_phase']
    result['diffusion_over_opposing_wave'] = -b/a if abs(a)>100*floors['wave_correlation'] and abs(b)>100*floors['diffusion'] else None
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ['root','run','panels']:
        p.add_argument(arg,type=Path)
    print(json.dumps(verify_rates(**vars(p.parse_args())),indent=2,allow_nan=False))
