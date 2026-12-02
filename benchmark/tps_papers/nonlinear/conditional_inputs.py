"""Format bridge for comparison ONLY, not wave inputs: conditional 3V forces."""
import argparse
import json
from pathlib import Path
from primary import checked

PIN = {'fast744_collisional_baseline_early': 'ecb095ebb7e37b5eec011c2b8c17272a56778b87630f26277cb7fd9fda1be9dd',
       'fast744_collisional_baseline': '591550b09c2b20116c5b0bf7c54385d32f152b6a7e5b111b6802962540ddc777'}


def decode(root):
    rows=[]
    for name,sha in PIN.items():
        rows.extend(json.loads(checked(root/'exploration_next/quasilinear'/(name+'.json'),sha))['results'])
    rows.sort(key=lambda r:r['time'])
    h=rows[0]['h']
    if any(r['h']!=h for r in rows):
        raise ValueError('mismatched conditional collision steps')
    def field(key,val):
        print(key,'=',json.dumps(val,allow_nan=False))
    field('h',h);field('time',[r['time'] for r in rows]);field('input_sha256',list(PIN.values()))
    for key in ['E_collision','E_escape','E_bath']:
        field(key,[r[key] for r in rows])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    decode(p.parse_args().root)
