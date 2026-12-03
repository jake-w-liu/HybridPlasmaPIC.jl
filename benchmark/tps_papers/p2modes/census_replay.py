"""Pure independent audit of native raw contour files (no plasma solver or archive).

Integer lattice addresses encode CCW position on the *finest permitted* perimeter.
File IDs encode first appearance on successively doubled meshes, NOT that order.
"""
from dataclasses import dataclass
from hashlib import sha256
from math import atan2, cos, fsum, isfinite, pi, sin, tau
from pathlib import Path
import re
import tomllib

MODELS = ('em', 'es', 'mirror', 'delayed')
SECTORS = ('boundary', '-1', '1')
BOUNDS = (.024, .075, .8, 1.05)
LEVELS = (60, 120, 240, 480, 960)  # 6 bottom, 24 right, 6 top, 24 left, then double
LIMIT = pi/3
ABS = tuple(f'{m}:{s}' for m in MODELS for s in SECTORS)
RAT = tuple(f'{m}/em:{s}' for m in MODELS[2:] for s in SECTORS)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def finite(x, label):
    need(type(x) in (int, float) and isfinite(x), 'not a finite real: '+label)
    return float(x)


def fields(d, names, label):
    need(isinstance(d, dict) and set(d) == set(names), 'wrong or missing columns: '+label)


def filebytes(path):
    need(path.is_file() and not path.is_symlink(), 'not a regular native file: '+str(path))
    return path.read_bytes()


def phase(x):
    return atan2(sin(x), cos(x))


def coordinate(addr):
    g0,g1,w0,w1 = BOUNDS
    if addr < 96: return (g0+(g1-g0)*(addr/96), w0)
    if addr < 480: return (g1, w0+(w1-w0)*((addr-96)/384))
    if addr < 576: return (g1+(g0-g1)*((addr-480)/96), w1)
    return (g0, w1+(w0-w1)*((addr-576)/384))


def addresses(size):
    return range(0, LEVELS[-1], LEVELS[-1]//size)


ARRIVAL = tuple(addr for j,n in enumerate(LEVELS) for i,addr in enumerate(addresses(n))
                if j == 0 or i % 2 == 1)


@dataclass
class Point:
    xy: tuple
    values: dict  # absolute and ratio -> (phase in radians, natural log |det|)
    action: float
    parity: float


def read_point(data, addr, label):
    node=tomllib.loads(data.decode())
    fields(node, ('lambda','determinants'), label)
    xy=node['lambda']; ref=coordinate(addr)
    need(isinstance(xy,list) and len(xy)==2 and
         all(abs(finite(v,label)-a) <= 8e-16 for v,a in zip(xy,ref)),
         'wrong node/file association or non-CCW coordinate: '+label)
    by=node['determinants']; fields(by, MODELS, label)
    values={}; action=parity=0.
    for m in MODELS:
        fields(by[m],SECTORS,m)
        for s in SECTORS:
            d=by[m][s]; k=m+':'+s
            cols=('phase','logabs') if s=='boundary' else ('phase','logabs','action_error','parity_leak')
            fields(d,cols,k)
            p,x=finite(d['phase'],k),finite(d['logabs'],k)
            need(abs(p)<=pi+2e-15, 'nonprincipal determinant phase: '+k)
            values[k]=(p,x)
            if s!='boundary':
                a,b=finite(d['action_error'],k),finite(d['parity_leak'],k)
                need(0<=a<1e-9 and 0<=b<1e-9,'failed native physical action/parity audit: '+k)
                action=max(action,a); parity=max(parity,b)
            if m in MODELS[2:]:
                p0,x0=values['em:'+s]
                values[f'{m}/em:{s}']=(phase(p-p0),finite(x-x0,k+' log ratio'))
    return Point(tuple(xy),values,action,parity)


def turns(angles):
    need(len(angles)>=4, 'too few contour samples')
    # Unit phasor quotient: no division by a dimensioned frequency step and
    # no exponentiation of log|det|. Include the last -> first edge explicitly.
    arcs=[phase(angles[(i+1)%len(angles)]-p) for i,p in enumerate(angles)]
    w=fsum(arcs)/tau; n=round(w)
    need(abs(w-n)<1e-9,'noninteger winding')
    return dict(integer=n, turns=w, max_arc_rad=max(map(abs,arcs)))


def decode_witness(raw):
    rows={}
    for i,line in enumerate(raw.decode('ascii').splitlines(),1):
        match=re.fullmatch(r'([1-9][0-9]*)\t([0-9a-f]{64})',line)
        need(match is not None and match[1]==str(i),'malformed, duplicate or reordered hash witness')
        rows[i]=match[2]
    return rows


def check_level(raw, n, ints, maximum, accepted, name):
    d=tomllib.loads(raw.decode()); fields(d, ('samples','integers','maximum_phase_increment','complete'),name)
    need(type(d['samples']) is int and d['samples']==n and d['complete'] is accepted,
         'forged completion, wrong sample count or wrong native stopping round: '+name)
    need(abs(finite(d['maximum_phase_increment'],name)-maximum)<2e-12,'incorrect native maximum phase arc: '+name)
    fields(d['integers'],ABS,name)
    need(all(type(v) is int and v==ints[k] for k,v in d['integers'].items()),'incorrect native integers: '+name)


def replay(folder, *, prefix=False, witness=None):
    folder=Path(folder); need(folder.is_dir() and not folder.is_symlink(),'missing native census directory')
    marker=folder/'complete.toml'
    # Never treat a pilot, level receipt, or prefix as a substitute for the endpoint.
    if not prefix: need(marker.is_file(),'incomplete native census: complete.toml absent')
    nodes={}; levels={}
    for p in folder.iterdir():
        if p.name in ('complete.toml','node-sha256.tsv'): continue
        m=re.fullmatch(r'(node|level)_(0|[1-9][0-9]*)\.toml',p.name)
        need(m is not None,'unexpected entry or noncanonical filename: '+p.name)
        store=nodes if m[1]=='node' else levels; store[int(m[2])]=p
    n=len(nodes)
    need(0<n<=len(ARRIVAL) and set(nodes)==set(range(1,n+1)),'missing, duplicate or extra native node IDs')
    pts={}; digests={}; witness_path=Path(witness) if witness else folder/'node-sha256.tsv'
    if not witness and not witness_path.exists(): witness_path=folder.with_name(folder.name+'.node-sha256.tsv')
    proof={}; ledger_sha=None
    if witness_path.exists():
        raw=filebytes(witness_path); proof=decode_witness(raw); ledger_sha=sha256(raw).hexdigest()
    need((not prefix and len(proof)==n) or (prefix and len(proof)<=n),'incomplete or mismatched contemporaneous byte witness')
    for i,addr in enumerate(ARRIVAL[:n],1):
        data=filebytes(nodes[i]); h=sha256(data).hexdigest(); digests[nodes[i].name]=h
        if i in proof: need(proof[i]==h,'native node digest mismatch: '+nodes[i].name)
        pts[addr]=read_point(data,addr,nodes[i].name)
    expected={j for j,k in enumerate(LEVELS) if k<=n}
    # One complete mesh may be present just before its level receipt is written.
    need(set(levels)==expected or (prefix and n in LEVELS and set(levels)==expected-{LEVELS.index(n)}),
         'missing or extraneous nested level receipt')
    rounds=[]; prev=None; terminal=None
    for j in sorted(levels):
        size=LEVELS[j]; order=list(addresses(size)); stats={
            key:turns([pts[a].values[key][0] for a in order]) for key in (*ABS,*RAT)}
        ints={key:stats[key]['integer'] for key in ABS}; worst=max(stats[k]['max_arc_rad'] for k in ABS)
        accepted=(j>=2 and all(v==prev[k]['integer'] for k,v in ints.items()) and
                  all(v>=0 for v in ints.values()) and worst<LIMIT and all(ints[m+':boundary']==0 for m in MODELS))
        raw=filebytes(levels[j]); check_level(raw,size,ints,worst,accepted,levels[j].name)
        digests[levels[j].name]=sha256(raw).hexdigest()
        rounds.append(dict(level=j, samples=size, producer_gate=accepted, columns=stats))
        if accepted:
            need(size==n, 'extra native nodes after first accepted stopping level')
            terminal=(size,ints,worst)
            if not prefix:
                need(all(stats[k]['max_arc_rad']<LIMIT and stats[k]['integer']==prev[k]['integer'] for k in RAT),
                     'unresolved or changing native ratio winding')
                for m in MODELS[2:]:
                    for s in SECTORS:
                        need(ints[f'{m}:{s}']-ints[f'em:{s}']==stats[f'{m}/em:{s}']['integer'],
                             'absolute and relative winding disagree')
                need(all(v>=0 for v in ints.values()),'negative final physical count')
        prev=stats
    if not prefix:
        need(terminal is not None,'forged endpoint: no independently accepted complete grid')
        raw=filebytes(marker); check_level(raw,*terminal,True,marker.name); digests[marker.name]=sha256(raw).hexdigest()
    inventory=sha256(''.join(f'{name}\t{h}\n' for name,h in sorted(digests.items())).encode()).hexdigest()
    return pts, dict(native_nodes=n, witnessed_nodes=len(proof), witness_sha256=ledger_sha,
                     inventory_sha256=inventory, maximum_action_error=max(p.action for p in pts.values()),
                     maximum_parity_leak=max(p.parity for p in pts.values()), rounds=rounds)
