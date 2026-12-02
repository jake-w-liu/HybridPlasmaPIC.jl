"""Bind an adaptive experiment to its real level producer and fixed P2 operator bytes.

The inherited run predates producer byte receipts. Its level summary is producer
output; its SHA ledger is a separate observer. Neither is a completed dyadic count.
"""
import argparse
import json
from pathlib import Path
from census_replay import BOUNDS, decode_witness, filebytes, need, replay
from freeze_adaptive_base import EXPECTED_MODEL, NETWORK_SHA, sha

# Physics of the dyadic base run (1192845 + sibling cfae6c6); later checker or
# census I/O changes do not change either evaluated function fragment below.
PIN = {
    'tps_open_modes.jl':'395ba1ff3f915dd2a6776187df0f144b016a1d77709f8f33bcf7c8d163aa2637',
    'tps_open_modes_green.jl':'daf8c3c5f67a700af88b08391a06fc61358b21d5f6cdee13de46b3460771b322',
    'tps_onset.jl':'5b997b4b83c409095a03ff94e9fded90c64f656219444ec44a12d2d43b0f4d43',
    'tps_trapped.jl':'6d8662fc065dfb881ec88c11221f7cc2d29ade2db86d5f0ddac20e47abe13d9b',
    'tps_open_kinetics.jl':'6eb54071159b2e0c55591d8f5a56f711dd014df3503043ebf9257c66428ae2a3',
    'tps_open_kinetics_exterior.jl':'0087982278bbe96b36026a1926144fa713d7f7b7b1afd54efb9dac86d4fcdad5',
    'tps_open_kinetics_geometry.jl':'2b059cb675f3cab4329c8fc79e7916721f451d580ddaf4b1039894f2f92fba4a',
    'tps_open_kinetics_matrix.jl':'0483fb66fbbe7b8fcb85f80f5fe89bc1742e598693d0030e2b5e8a3bf907c504',
    'tps_open_kinetics_orbits.jl':'06cab0a55c05574b6b727c19f7ec4b469611cdaf944644aef27d5b2099a89825',
    'census.jl':'b0bf2c6e8aab112337027c80e0ae4282eff31ddede1a425e0fb0c9a76ece6cff',
    'native.jl':'d0651fca301a01337031ad86fc7cf0782b3fa38e64f9fded83e8344d365f0528',
}
FRAGMENTS = {'census.jl':(b'function census_evaluator',b'# Counterclockwise rectangle'),
             'native.jl':(b'function network_input',b'function native_case')}
MODEL = dict(**EXPECTED_MODEL, orbit_subcells=2, turning_geometry_order=32,
             perpendicular_degree=2, half_range_quadrature_order=192, cold_closure_strength=2.,
             cold_closure_order=8, green_projection_order=24, phi0=110., plateau_join=.1,
             bump_center_velocity=.22, bump_half_width=25., beam_fraction=.005,
             source_quadrature_atol=2e-11, Fourier_ansatz='exp(lambda*t+i*ky*y)',
             determinant='det(P^H*(J+contact*F-orbit(F)-cold(F)-Q*a)); separate eliminated boundary',
             ports='left/right frozen O,X; only X returned; ordinary and kinetic channels transparent')


def seal(root, driver, modules, kinetics):
    """Snapshot only the physical source; no trajectories, roots or contour data."""
    data={}
    for key,digest in PIN.items():
        if key in FRAGMENTS:
            b=filebytes(driver/key); start,end=FRAGMENTS[key]; b=b[b.index(start):b.index(end)]
        else:
            b=filebytes((kinetics if key.startswith('tps_open_kinetics') else modules)/key)
        need(sha(b)==digest,'different physical implementation: '+key); data[key]=b
    out=root/'model-source'; out.mkdir()
    for k,b in data.items(): (out/k).write_bytes(b)
    d=dict(schema='p2modes.adaptive-physical-model.v1',source_sha256=PIN,
           base_physics_commit='1192845c8a94e04ba40389be974c9e2087ffd639',
           kinetics_commit='cfae6c6cc123181b11cf9690ca1001f47f5cfd40',
           frozen_return_sha256=NETWORK_SHA,parameters=MODEL,
           seed_identity_sha256=sha(filebytes(root/'seed-identity.json')))
    with (root/'model-provenance.json').open('x') as f: json.dump(d,f,indent=2,sort_keys=True);f.write('\n')


def seed(root, uniform, witness=None):
    """Independent replay of immutable base/caller-supplied original source (read only)."""
    need(not root.resolve().is_relative_to(uniform.resolve()) and not uniform.resolve().is_relative_to(root.resolve()),
         'adaptive experiment and original source must be separate')
    base=root/'base'; pts,r=replay(base,prefix=True)
    names={f'node_{i}.toml' for i in range(1,61)}|{'level_0.toml','node-sha256.tsv'}
    need({p.name for p in base.iterdir()}==names and len(pts)==60 and len(r['rounds'])==1,
         'not exactly the measured complete 60-node base level')
    d=json.loads(filebytes(root/'seed-identity.json')); raw=filebytes(base/'level_0.toml')
    need(raw==filebytes(uniform/'level_0.toml') and sha(raw)==d['source_level_sha256'], 'wrong producer level manifest')
    if witness is None:
        witness=uniform/'node-sha256.tsv'
        if not witness.exists(): witness=uniform.with_name(uniform.name+'.node-sha256.tsv')
    # The source may still be running. Compare only the 60 immutable receipt
    # lines needed by this experiment, never later levels or a completion flag.
    need(witness.is_file() and not witness.is_symlink(),'missing or nonregular original SHA witness')
    with witness.open('rb') as stream: first=b''.join(stream.readline() for _ in range(60))
    original=decode_witness(first); local=decode_witness(filebytes(base/'node-sha256.tsv'))
    need(original==local and len(local)==60, 'base does not match original SHA witness')
    for i,h in original.items():
        path=f'node_{i}.toml'; need(sha(filebytes(uniform/path))==h,'original physics bytes do not match their witness: '+path)
    need(d['schema']=='p2modes.independent-adaptive-base.v1' and d['model']==EXPECTED_MODEL and
         d['bounds']==list(BOUNDS) and d['networks']==['em','es','mirror','delayed'] and
         (d['base_edge_steps'],d['uniform_base_nodes'],d['triadic_denominator'])==([6,24,6,24],60,3**9) and
         d['network_sha256']==sha(filebytes(root/'frozen-input.bin'))==NETWORK_SHA and
         d['seed_inventory_sha256']==r['inventory_sha256'] and d['seed_witness_sha256']==r['witness_sha256'] and
         d['base_node_sha256']=={str(i):h for i,h in original.items()}, 'incorrect adaptive seed identity')
    m=json.loads(filebytes(root/'model-provenance.json')); md=root/'model-source'
    need(m['schema']=='p2modes.adaptive-physical-model.v1' and m['parameters']==MODEL and m['source_sha256']==PIN and
         m['seed_identity_sha256']==sha(filebytes(root/'seed-identity.json')) and m['frozen_return_sha256']==NETWORK_SHA and
         m['base_physics_commit']=='1192845c8a94e04ba40389be974c9e2087ffd639' and
         m['kinetics_commit']=='cfae6c6cc123181b11cf9690ca1001f47f5cfd40' and
         {p.name for p in md.iterdir()}==set(PIN) and all(sha(filebytes(md/k))==h for k,h in PIN.items()),
         'physical implementation/parameter identity mismatch')
    info=dict(original_level_manifest_sha256=sha(raw),base_inventory_sha256=r['inventory_sha256'],
              base_witness_sha256=r['witness_sha256'],original_ledger=str(witness),
              original_receipt_kind=('native_byte_ledger' if witness==uniform/'node-sha256.tsv' else 'separate_observer'),
              physical_model=m,seed_identity_sha256=m['seed_identity_sha256'])
    # Uniform replay's finest-address convention: address 16 is base tick 1.
    return {(addr//16)*3**9:p for addr,p in pts.items()},info


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('experiment',type=Path)
    p.add_argument('--driver',type=Path,default=Path(__file__).parent)
    p.add_argument('--modules',type=Path,default=Path(__file__).resolve().parents[3]/'src/verification')
    p.add_argument('--kinetics',type=Path,help='isolated sibling source directory; defaults to integrated modules')
    a=p.parse_args();seal(a.experiment,a.driver,a.modules,a.kinetics or a.modules)
