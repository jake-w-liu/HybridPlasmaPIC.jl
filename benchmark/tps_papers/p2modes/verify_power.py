"""Check fresh physical-rate budgets against fixed P2 power checkpoints."""
import argparse
import json
from pathlib import Path
import tomllib
from live_blocks import checked, manifest
from verify import gate, check_mode, checkpoint


NAMES = {'trapped_ambient':'ambient_trapped','trapped_energetic':'energetic_trapped',
         'passing':'passing_with_incoming','cold':'localized_cold','face_flux':'photon'}


def run(root,case,budget,other=None,control=None):
    cat = manifest(root)
    def pinned(file):
        name = 'research_v4/exterior/'+file+'.json'
        return json.loads(checked(root/name,cat[name]))
    def rates(new,fixed):
        return {p:gate(abs(new['rates'][p]+fixed[NAMES[p]]),3e-8, p+' work rate') for p in NAMES}
    a=tomllib.loads(budget.read_text())
    if case in ('coarse-pair','fine-pair'):
        grid=case.split('-')[0]; errors={}
        for sector,parity in [('minus',-1),('plus',1)]:
            for network in ('mirror','delayed'):
                if (grid,sector,network)==('coarse','minus','mirror'):
                    ref=pinned('DILUTE8P6_CORR010_Q320_B150_EM_X_MIRROR_CONTINUATION')
                    point,=[p for br in ref['branches'] for p in br['points'] if p['reflection']==-.9]
                else:
                    point=pinned(checkpoint(grid,parity,'em',network).split('/')[-1])
                if point['converged'] is not True:
                    raise ValueError('incomplete source control')
                g=point['audit']; f=a[sector][network]
                row={key:gate(abs(f[key]-g[entry]),3e-8,entry) for key,entry in [
                    ('flux','source_electromagnetic_flux_out'),('energy','interior_EM_energy')]}
                storage=g.get('external_network_stored_energy',0.0 if network=='mirror' else None)
                row['storage']=gate(abs(f['storage']-storage),3e-9,'external network stored energy')
                e=g['interior_EM_energy']; raw=g['population_electric_work']
                ref_rates={name:raw[name]/(2*e) for name in raw}
                ref_rates['photon']=g['source_electromagnetic_flux_out']/(2*e)
                row.update(rates(f,ref_rates)); errors[sector+'_'+network]=row
        fixed=a['fixed_work_gap_after']; actual=a['plus_minus_gap_delayed']
        if a['fixed_work_wrong_sign'] is not True or not actual<0<fixed:
            raise ValueError('wrong delayed opposite-sign control')
        gate(abs(a['kinetic_delta_closure_difference']),1e-8,'kinetic reconstruction')
        return dict(absolute_errors=errors,actual_gap=actual,fixed_work_gap=fixed,
                    delay_contributions=a['delay_contributions'])
    if case=='coarse':
        ref=pinned('DILUTE8P6_CORR010_Q320_B150_EM_X_MIRROR_POWER_COMPARISON')
        mirror,=[x for x in ref['rows'] if x['reflection']==-.9]
        return dict(open=rates(a['minus']['open'],ref['baseline_EM_energy_normalized_power_rates']),
                    mirror=rates(a['minus']['mirror'],mirror['EM_energy_normalized_power_rates']))
    if case!='fine-positive' or not other or not control:
        raise ValueError('fine-positive requires independent open/positive budgets and control directory')
    b=tomllib.loads(other.read_text()); ref=pinned('MIRROR_FINE_WORK_VALIDATION')
    ok=check_mode(root,cat,control,'fine',-1,'em','positive')
    shifted = b['growth']-a['growth']; fixed = b['rates']['face_flux']-a['rates']['face_flux']
    if not shifted<0<fixed:
        raise ValueError('lost opposite-sign photon-only control')
    errors={}
    for loc,f in [('open',a),('mirrored',b)]:
        g=ref[loc+'_mode']; errors[loc]=rates(f,g['EM_energy_normalized_power_rates'])
        for field,name in [('flux','source_photon_flux'),('energy','continuous_Bx_inclusive_EM_energy')]:
            errors[loc][field]=gate(abs(f[field]-g[name]),3e-8,name)
    errors['growth_shift']=gate(abs(shifted-ref['actual_growth_shift']),3e-8,'physical growth shift')
    errors['fixed_work']=gate(abs(fixed-ref['photon_only_fixed_work_predicted_growth_shift']),3e-8,'fixed-work prediction')
    return dict(actual_growth_shift=shifted,fixed_work_shift=fixed,mode=ok,absolute_errors=errors)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path);p.add_argument('case',choices=('coarse','fine-positive','coarse-pair','fine-pair'))
    p.add_argument('budget',type=Path);p.add_argument('other',nargs='?',type=Path);p.add_argument('control',nargs='?',type=Path)
    a=p.parse_args(); print(json.dumps(run(a.archive,a.case,a.budget,a.other,a.control),indent=2,allow_nan=False))
