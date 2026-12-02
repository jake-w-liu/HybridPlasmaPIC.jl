"""Independent binary, closed-contour and stopping-rule check. No model evaluation.

This reader does not import the Julia producer, its plans, phase increments, or
its winding estimates to make refinement decisions. A plan is compared *after*
constructing the required new addresses from the preceding measured mesh.
"""
from fractions import Fraction
from hashlib import sha256
import json
import math
import re
import struct
import tomllib
from census_replay import (ABS, RAT, MODELS, SECTORS, BOUNDS, Point, fields,
                           filebytes, finite, need)
from adaptive_provenance import seed

Q=19683                         # integer ticks per base edge (3^9)
PERIOD=60*Q
COLUMNS=ABS+RAT
ARC=math.pi/3
BEND=math.log(3.)
END='adaptive-endpoint.toml'
WIRE=struct.Struct('<8sqdd'+'dd4d4d'*4)


def xy(t):
    corners=((.024,.8),(.075,.8),(.075,1.05),(.024,1.05),(.024,.8))
    base=(0,6,30,36,60)
    for j in range(4):
        if base[j]*Q<=t<base[j+1]*Q:
            u=float(Fraction(t-base[j]*Q,(base[j+1]-base[j])*Q))
            return tuple(a+(b-a)*u for a,b in zip(corners[j],corners[j+1]))
    raise ValueError('out-of-domain perimeter tick')


def wrap(x): return math.remainder(x,math.tau)


def binary(b,t):
    need(t%Q!=0 and len(b)==WIRE.size==352,'base/dyadic tick or corrupted binary length')
    magic,ident,x,y,*v=WIRE.unpack(b)
    need(magic==b'TPSACN01' and ident==t and
         max(abs(finite(a,'coordinate')-b) for a,b in zip((x,y),xy(t)))<=8e-16,'misbound binary coordinate/frame')
    data={}; ix=0; action=parity=0.
    for m in MODELS:
        for s in SECTORS:
            k=m+':'+s; p=finite(v[ix],k); l=finite(v[ix+1],k); ix+=2
            need(abs(p)<=math.pi+2e-15,'nonprincipal binary phase'); data[k]=(p,l)
            if s!='boundary':
                a=finite(v[ix],k); b=finite(v[ix+1],k); ix+=2
                need(0<=a<1e-9 and 0<=b<1e-9,'failed kinetic action or parity audit')
                action=max(a,action); parity=max(b,parity)
            if m in ('mirror','delayed'):
                po,lo=data['em:'+s];data[f'{m}/em:{s}']=(wrap(p-po),finite(l-lo,'relative log magnitude'))
    need(ix==len(v),'unconsumed binary payload')
    return Point((x,y),data,action,parity)


def mesh(points,previous=None):
    """Independently unwrap *absolute and relative* phasors. Include the closure edge."""
    ts=sorted(points); n=len(ts); index={t:i for i,t in enumerate(ts)}
    angular={}; logabs={}; columns={}; w={}; noninteger=0.; hot=set(); alias=0
    for k in COLUMNS:
        p,l=zip(*(points[t].values[k] for t in ts)); d=[wrap(p[(i+1)%n]-p[i]) for i in range(n)]
        turns=math.fsum(d)/math.tau; r=abs(turns-round(turns)); need(r<1e-9,'open/noninteger contour: '+k)
        w[k]=round(turns); noninteger=max(noninteger,r); angular[k]=d; logabs[k]=l
        mx=max(map(abs,d)); hot.update(i for i,delta in enumerate(d) if abs(delta)>=ARC)
        columns[k]=dict(integer=w[k],max_arc_rad=mx,closure_arc_rad=d[-1],integer_error=r,
                        minimum_log_magnitude=min(l),maximum_log_magnitude=max(l))
    for k in RAT:
        ctrl,sec=k.split('/em:'); v=angular[k]
        for i,(c,p,a) in enumerate(zip(angular[ctrl+':'+sec],angular['em:'+sec],v)):
            h=(c-p-a)/math.tau; need(abs(h-round(h))<1e-10,'failed controlled/open phase cancellation')
            if round(h)!=0: hot.add(i); alias+=1
    hidden=hazards=parents=0; max_back=max_bend=0.; discoveries=[]
    if previous is not None:
        lefts=sorted(previous)
        for lt,rt in zip(lefts,lefts[1:]+[PERIOD]):
            i=index[lt]; j=index[rt] if rt<PERIOD else n
            if j==i+1: continue
            need(j==i+3 and tuple(ts[i+1:i+3])==((2*lt+rt)//3,(lt+2*rt)//3) and (rt-lt)%3==0,
                 'not a measured, nested, exact trisection'); parents+=1
            for k in COLUMNS:
                child=angular[k][i:j]; total=math.fsum(child); parent=wrap(points[rt%PERIOD].values[k][0]-points[lt].values[k][0])
                h=(total-parent)/math.tau; q=round(h);need(abs(q-h)<1e-10,'nonclosing child phases')
                back=math.fsum(map(abs,child))-abs(total); l=logabs[k]; lo,hi=l[i],l[j%n]
                bend=max(abs(l[i+1]-(2*lo+hi)/3),abs(l[i+2]-(lo+2*hi)/3))
                finite(bend,'child log-magnitude deviation');finite(back,'within-parent phase backtracking')
                max_back=max(max_back,back); max_bend=max(max_bend,bend)
                if q or back>=ARC or bend>=BEND:
                    hazards+=1; hidden+=abs(q); hot.update(range(i,j))
                    discoveries.append(dict(column=k,base_interval_ticks=[lt,rt],hidden_turn=q,
                                            backtrack_rad=back,log_magnitude_bend=bend))
    resolved=(not hot)
    if resolved:
        need(all(w[m+':boundary']==0 for m in MODELS),'resolved eliminated boundary winding is not zero')
        need(all(w[k]>=0 for k in ABS),'negative resolved physical winding')
        for k in RAT:
            m,s=k.split('/em:');need(w[k]==w[m+':'+s]-w['em:'+s],'relative and absolute counts disagree')
    if previous is None: selected=set(range(n)); policy='forced-global-trisection'
    elif hot:
        selected={(i+off)%n for i in hot for off in (-1,0,1)}; policy='hazards-and-neighbours'
    else:
        selected=set(); policy='all-column-extrema-and-fixed-calibration'
        for k in COLUMNS:
            d=angular[k]; l=logabs[k]; mx=max(map(abs,d))
            if mx>1e-8:
                i=next(i for i,r in enumerate(d) if abs(r)>=mx-1e-11)
                selected.update(((i-1)%n,i,(i+1)%n))
            if max(l)-min(l)>1e-8:
                i=next(i for i,r in enumerate(l) if r<=min(l)+1e-11);selected.update(((i-1)%n,i))
        for base_t in (2,15,24,33,45,56): selected.add(index[base_t*Q])
    wanted=[]
    for i in sorted(selected):
        l=ts[i];r=ts[i+1] if i+1<n else PERIOD
        if (r-l)%3:
            # The native solver need not construct a hypothetical *next* plan
            # on a valid stopping mesh. An actual further round must fit.
            wanted=None
            break
        wanted.extend(((2*l+r)//3,(l+2*r)//3))
    if wanted is not None:
        need(len(set(wanted))==len(wanted) and all(t not in points and t%Q!=0 for t in wanted),'duplicate, dyadic or already measured new coordinate')
    out=dict(samples=n,integer=w,max_arc_rad={k:c['max_arc_rad'] for k,c in columns.items()},
             resolved=resolved,maximum_turn_closure=noninteger,local_quotient_alias_cells=alias,
             absolute_hidden_turns=hidden,parent_column_hazards=hazards,maximum_backtrack_rad=max_back,
             maximum_log_magnitude_bend=max_bend,measured_subdivided_edges=parents,next_policy=policy)
    return out,columns,wanted,discoveries


def check_report(raw,d):
    """Do not infer completion from the producer's TOML. Check every value."""
    doc=tomllib.loads(raw.decode());fields(doc,d,'adaptive round manifest')
    for k,v in d.items():
        if k=='max_arc_rad':
            fields(doc[k],v,k)
            for c,a in v.items(): need(abs(finite(doc[k][c],c)-a)<2e-11,'incorrect reported phase bound: '+c)
        elif k=='integer': fields(doc[k],v,k);need(all(type(doc[k][c]) is int and doc[k][c]==a for c,a in v.items()),'incorrect reported windings')
        elif type(v) is float: need(abs(finite(doc[k],k)-v)<2e-11,'incorrect adaptive metric: '+k)
        else: need(type(doc[k])==type(v) and doc[k]==v,'incorrect adaptive summary: '+k)


def inventory(path,expected):
    need(path.is_dir() and not path.is_symlink() and {p.name for p in path.iterdir()}==set(expected),
         'missing, unexpected or misordered experiment inventory: '+str(path))


def replay_adaptive(root,uniform,witness=None):
    need((root/END).is_file(),'separate adaptive experiment has no native endpoint')
    points,base=seed(root,uniform,witness); prior=None; previous=None
    expected={1:{'lane.toml','points-sha256.tsv'},2:{'lane.toml','points-sha256.tsv'}}
    ledgers={}; pos={1:0,2:0}; rounds=[]; manifests=set(); plans=set(); processes=[]
    for lane in (1,2):
        d=root/f'lane_{lane}'; raw=filebytes(d/'points-sha256.tsv'); rows=[]; ticks=set()
        for line in raw.splitlines(keepends=True):
            m=re.fullmatch(rb'([1-9][0-9]*)\t([a-f0-9]{64})\n',line);need(m,'invalid adaptive SHA ledger')
            t=int(m[1]);need(t%Q!=0 and 1+t%2==lane and t not in ticks,'duplicate, dyadic or foreign-lane record')
            rows.append((t,m[2].decode()));ticks.add(t)
        ledgers[lane]=rows; meta=tomllib.loads(filebytes(d/'lane.toml').decode())
        fields(meta,('lane','pid','julia','blas_threads','julia_threads','physical_input_sha256','base_identity_sha256'),'lane receipt')
        need(meta['lane']==lane and meta['blas_threads']==meta['julia_threads']==1 and type(meta['pid']) is int and meta['pid']>0 and
             meta['physical_input_sha256']==base['physical_model']['frozen_return_sha256'] and
             meta['base_identity_sha256']==base['seed_identity_sha256'],'wrong worker/model identity or thread count')
        processes.append(meta)
    need(processes[0]['pid']!=processes[1]['pid'] and processes[0]['julia']==processes[1]['julia'],'duplicate or incompatible evaluator lanes')
    for rnd in range(11):
        report,columns,plan,hazards=mesh(points,prior)
        stop=rnd>=2 and report['resolved'] and previous['resolved'] and report['integer']==previous['integer']
        if rnd==1: need(report['measured_subdivided_edges']==60,'missing forced global hidden-turn calibration')
        if stop: report['next_policy']='stop-after-resolved-confirmation'
        report.update(round=rnd,complete=bool(stop),schema='p2modes.independent-calibrated-adaptive.v1')
        name=f'round_{rnd}.toml'; manifests.add(name);check_report(filebytes(root/'rounds'/name),report)
        rounds.append(dict(**report,columns=columns,refinement_hazards=hazards))
        if stop:
            check_report(filebytes(root/END),report)
            need(filebytes(root/END)==filebytes(root/'rounds'/name) and filebytes(root/'halt')==b'complete\n',
                 'forged final marker or extra refinement after convergence');break
        need(plan is not None and rnd<10 and len(points)-60+len(plan)<=768,'no resolved endpoint within fixed adaptive depth or sample budget')
        nm=f'plan_{rnd}.txt';plans.add(nm); raw=filebytes(root/'plans'/nm); txt=''.join(f'{t}\n' for t in plan).encode()
        need(raw==txt,'wrong selected edges/order, duplicate or missing forced calibration nodes'); stamp=sha256(raw).hexdigest()+'\n'
        prior=sorted(points); previous=report
        for lane in (1,2):
            d=root/f'lane_{lane}'; nm=f'done_{rnd}.sha256';expected[lane].add(nm)
            need(filebytes(d/nm)==stamp.encode(),'lane plan receipt does not bind this round')
        for t in plan:
            lane=1+t%2; i=pos[lane]; nm=f'p_{t}.bin';expected[lane].add(nm); b=filebytes(root/f'lane_{lane}'/nm)
            need(i<len(ledgers[lane]) and ledgers[lane][i]==(t,sha256(b).hexdigest()),'new evaluation out of order or binary/producer SHA mismatch')
            pos[lane]+=1; points[t]=binary(b,t)
    else: raise ValueError('no physically resolved adaptive endpoint')
    for lane in (1,2):
        need(len(ledgers[lane])==pos[lane],'extra witnessed node after endpoint');inventory(root/f'lane_{lane}',expected[lane])
    inventory(root/'plans',plans);inventory(root/'rounds',manifests)
    inventory(root,('plans','rounds','base','lane_1','lane_2','model-source','model-provenance.json','seed-identity.json','frozen-input.bin',END,'halt'))
    hashes={str(p.relative_to(root)):sha256(filebytes(p)).hexdigest() for p in root.rglob('*') if p.is_file()}
    digest=sha256(''.join(f'{k}\t{v}\n' for k,v in sorted(hashes.items())).encode()).hexdigest()
    return points,dict(source=base,workers=processes,rounds=rounds,base_nodes=60,
                       new_measured_nodes=len(points)-60,new_measured_per_lane=pos,raw_artifacts=len(hashes),
                       inventory_sha256=digest,native_endpoint_sha256=hashes[END],
                       maximum_action_error=max(p.action for p in points.values()),maximum_parity_leak=max(p.parity for p in points.values()))
