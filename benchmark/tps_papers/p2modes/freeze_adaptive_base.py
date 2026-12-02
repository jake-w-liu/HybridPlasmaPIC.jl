"""Freeze ONE measured native mesh as a seed, never as a completed physical count."""
import argparse
import hashlib
import json
from pathlib import Path
from census_replay import decode_witness, filebytes, need, replay

Q=3**9
BASE=60
NETWORK_SHA='649191a0426358950c4c12f77e85e730beb5749e0f56d87f5e764a3460c71588'
EXPECTED_MODEL=dict(length=32.,space_cells=24,degree=5,orbit_degree=5,energy_order=10,
                    energy_panel_width=5.,cold_nx=32,exterior_nx=24,ky=.35,omega_c=1.5,
                    thermal_speed=1/52,ambient_density=.002,corrugation_amplitude=.1,
                    mirror_r=-.9,delays=[0.,1.78],sectors=[-1,1])

def sha(b): return hashlib.sha256(b).hexdigest()


def freeze(src,control,dst,witness=None):
    src=Path(src); dst=Path(dst); control=Path(control)
    need(not dst.resolve().is_relative_to(src.resolve()),'new experiment must be separate from uniform source')
    need(not dst.exists(),'output must be new'); frozen=filebytes(control)
    need(sha(frozen)==NETWORK_SHA,'wrong physical return projector')
    proof=Path(witness) if witness is not None else src/'node-sha256.tsv'
    if witness is None and not proof.exists(): proof=src.with_name(src.name+'.node-sha256.tsv')
    need(proof.is_file() and not proof.is_symlink(),'missing regular base SHA witness')
    # The original job may be appending later receipts. No tail data or final
    # marker can enter the seed, even when the original inventory is live.
    with proof.open('rb') as stream: first=b''.join(stream.readline() for _ in range(60))
    witnessed=decode_witness(first);need(len(witnessed)==60,'no witnessed 60-node base level')
    raw={}
    for i in range(1,61):
        name=f'node_{i}.toml'; raw[name]=filebytes(src/name)
        need(sha(raw[name])==witnessed[i], 'base node witness disagrees: '+name)
    raw['level_0.toml']=filebytes(src/'level_0.toml')
    raw['node-sha256.tsv']=''.join(f'{i}\t{witnessed[i]}\n' for i in range(1,61)).encode()
    dst.mkdir(); base=dst/'base'; base.mkdir()
    for name,b in raw.items(): (base/name).write_bytes(b)
    _,r=replay(base,prefix=True); need(r['native_nodes']==60 and len(r['rounds'])==1,'missing finished CCW base mesh')
    need(not r['rounds'][0]['producer_gate'],'a base level is not a full census')
    (dst/'frozen-input.bin').write_bytes(frozen)
    identity=dict(schema='p2modes.independent-adaptive-base.v1',scope='first measured native level; not an endpoint',
        bounds=[.024,.075,.8,1.05],model=EXPECTED_MODEL,uniform_base_nodes=60,base_edge_steps=[6,24,6,24],
        triadic_denominator=Q,networks=['em','es','mirror','delayed'],network_sha256=NETWORK_SHA,
        source_ledger=str(proof.resolve()),source_level_sha256=sha(raw['level_0.toml']),
        seed_inventory_sha256=r['inventory_sha256'],seed_witness_sha256=r['witness_sha256'],
        base_node_sha256={str(i):witnessed[i] for i in range(1,61)})
    (dst/'seed-identity.json').write_text(json.dumps(identity,indent=2,sort_keys=True)+'\n')
    (dst/'plans').mkdir(); ticks=sorted(j*Q+k*(Q//3) for j in range(60) for k in (1,2))
    (dst/'plans/plan_0.txt').write_text(''.join(f'{t}\n' for t in ticks))
    return identity

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('uniform',type=Path);p.add_argument('control',type=Path);p.add_argument('new_experiment',type=Path)
    p.add_argument('--source-witness',type=Path,help='original digest ledger when relocated separately')
    a=p.parse_args();d=freeze(a.uniform,a.control,a.new_experiment,a.source_witness)
    print('Frozen complete measured level (not a census endpoint):',d['seed_inventory_sha256'])
