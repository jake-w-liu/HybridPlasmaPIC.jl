"""Bind an adaptive experiment to its real level producer and fixed P2 operator bytes.

The inherited run predates producer byte receipts. Its level summary is producer
output; its SHA ledger is a separate observer. Neither is a completed dyadic count.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tomllib
from census_replay import BOUNDS, decode_witness, filebytes, need, replay
from freeze_adaptive_base import EXPECTED_MODEL, NETWORK_SHA, sha

# Physics of the dyadic base run (1192845 + sibling cfae6c6); later checker or
# census I/O changes do not change either evaluated function fragment below.
with Path(__file__).with_name('adaptive-source.toml').open('rb') as f:
    SOURCE = tomllib.load(f)
PIN = SOURCE['source_sha256']
FRAGMENTS = {'census.jl':(b'function census_evaluator',b'# Counterclockwise rectangle'),
             'native.jl':(b'function network_input',b'function native_case')}
MODEL = dict(**EXPECTED_MODEL, orbit_subcells=2, turning_geometry_order=32,
             perpendicular_degree=2, half_range_quadrature_order=192, cold_closure_strength=2.,
             cold_closure_order=8, green_projection_order=24, phi0=110., plateau_join=.1,
             bump_center_velocity=.22, bump_half_width=25., beam_fraction=.005,
             source_quadrature_atol=2e-11, Fourier_ansatz='exp(lambda*t+i*ky*y)',
             determinant='det(P^H*(J+contact*F-orbit(F)-cold(F)-Q*a)); separate eliminated boundary',
             ports='left/right frozen O,X; only X returned; ordinary and kinetic channels transparent')


def seal(root, driver, modules, kinetics, *, git_model=None):
    """Snapshot only the physical source; no trajectories, roots or contour data."""
    data={}
    for key,digest in PIN.items():
        if key in FRAGMENTS:
            b=filebytes(driver/key); start,end=FRAGMENTS[key]; b=b[b.index(start):b.index(end)]
        elif git_model is not None:
            rev = SOURCE['kinetics_commit' if key.startswith('tps_open_kinetics') else 'base_physics_commit']
            blob = f'{rev}:src/verification/{key}'
            try:
                b = subprocess.check_output(['git', '--no-lazy-fetch', '-C', str(git_model),
                                             'cat-file', 'blob', blob], stderr=subprocess.PIPE)
            except subprocess.CalledProcessError as err:
                raise ValueError(f'cannot read pinned local Git blob {blob}; use a full checkout '
                                 'or pass --modules and --kinetics') from err
        else:
            b=filebytes((kinetics if key.startswith('tps_open_kinetics') else modules)/key)
        need(sha(b)==digest,'different physical implementation: '+key); data[key]=b
    identity=sha(filebytes(root/'seed-identity.json'))
    need(not (root/'model-provenance.json').exists(), 'physical model already sealed')
    out=root/'model-source'; out.mkdir()
    for k,b in data.items(): (out/k).write_bytes(b)
    d=dict(schema='p2modes.adaptive-physical-model.v1',source_sha256=PIN,
           base_physics_commit=SOURCE['base_physics_commit'], kinetics_commit=SOURCE['kinetics_commit'],
           frozen_return_sha256=NETWORK_SHA,parameters=MODEL,seed_identity_sha256=identity)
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
    need(md.is_dir() and not md.is_symlink(), 'missing or external physical model-source directory')
    need(m['schema']=='p2modes.adaptive-physical-model.v1' and m['parameters']==MODEL and m['source_sha256']==PIN and
         m['seed_identity_sha256']==sha(filebytes(root/'seed-identity.json')) and m['frozen_return_sha256']==NETWORK_SHA and
         m['base_physics_commit']==SOURCE['base_physics_commit'] and
         m['kinetics_commit']==SOURCE['kinetics_commit'] and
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
    p.add_argument('--modules',type=Path,help='directory containing the original model sources')
    p.add_argument('--kinetics',type=Path,help='directory containing the original kinetic sources; defaults to --modules')
    p.add_argument('--git-model',type=Path,help='read the original physical source blobs from these two pinned local Git revisions')
    a=p.parse_args()
    if a.git_model is not None and (a.modules is not None or a.kinetics is not None):
        p.error('choose --git-model or module source directories, not both')
    modules=a.modules or Path(__file__).resolve().parents[3]/'src/verification'
    try:
        seal(a.experiment,a.driver,modules,a.kinetics or modules,git_model=a.git_model)
    except (OSError, ValueError) as err:
        p.exit(1, f'Cannot seal adaptive model: {err}\n')
