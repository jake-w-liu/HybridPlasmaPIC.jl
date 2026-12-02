"""Verify the native triadic extension of a finished, unresolved uniform census."""
from hashlib import sha256
from math import pi
import re
import tomllib
from census_replay import (ABS, RAT, MODELS, SECTORS, LIMIT, need, fields, finite, filebytes,
                           decode_witness, read_point, check_level, replay, turns, phase)


Q=3**7


def statistics(keys, samples):
    stats={}; candidates=set(); scores=[0.]*len(keys)
    for col in (*ABS,*RAT):
        ang=[samples[t].values[col][0] for t in keys]
        arcs=[abs(phase(ang[(i+1)%len(ang)]-a)) for i,a in enumerate(ang)]
        stats[col]=turns(ang); top=max(arcs)
        if top>1e-8: candidates.add(next(i for i,x in enumerate(arcs) if x>=top-1e-11))
        scores=[max(a,b) for a,b in zip(scores,arcs)]
    peak=max(scores); resolved=peak<LIMIT; cnt={k:x['integer'] for k,x in stats.items()}
    if resolved:
        need(all(cnt[m+':boundary']==0 for m in MODELS) and all(cnt[k]>=0 for k in ABS),
             'resolved extension with eliminated zeros or negative count')
        need(all(cnt[f'{m}/em:{s}']==cnt[f'{m}:{s}']-cnt['em:'+s] for m in MODELS[2:] for s in SECTORS),
             'resolved extension ratio identity failed')
        candidates.update(i for i,x in enumerate(scores) if x>=pi/4)
        if not candidates:candidates={0}
    else: candidates={i for i,x in enumerate(scores) if x>=LIMIT}
    edges=sorted({(i+j)%len(keys) for i in candidates for j in (-1,0,1)})
    return stats,cnt,peak,resolved,edges


def check_report(path,j,n,resolved,complete,peak,ints):
    raw=filebytes(path); d=tomllib.loads(raw.decode())
    fields(d,('schema','round','samples','resolved','complete','maximum_phase_increment','integers'),str(path))
    need(d['schema']=='native-triadic-census-v1' and type(d['round']) is int and d['round']==j and
         type(d['samples']) is int and d['samples']==n and d['resolved'] is resolved and d['complete'] is complete,
         'forged or inconsistent adaptive round/endpoint')
    need(abs(finite(d['maximum_phase_increment'],'adaptive maximum')-peak)<2e-12,'incorrect adaptive phase arc')
    fields(d['integers'],(*ABS,*RAT),'adaptive winding columns')
    need(all(type(d['integers'][k]) is int and d['integers'][k]==v for k,v in ints.items()),'forged adaptive winding')
    return sha256(raw).hexdigest()


def extension_source(uniform):
    base,u=replay(uniform,prefix=True); n=len(base)
    need(n in (240,480,960) and u['rounds'][-1]['samples']==n and n==u['witnessed_nodes'],
         'incomplete or unwitnessed uniform source for extension')
    last=u['rounds'][-1]; umarker=uniform/'complete.toml'; receipt=None
    if last['producer_gate']:
        cols=last['columns']; raw=filebytes(umarker)
        check_level(raw,n,{k:cols[k]['integer'] for k in ABS},max(cols[k]['max_arc_rad'] for k in ABS),True,'uniform endpoint')
        receipt=sha256(raw).hexdigest(); prev=u['rounds'][-2]['columns']
        need(any(cols[k]['max_arc_rad']>=LIMIT or cols[k]['integer']!=prev[k]['integer'] for k in RAT),
             'uniform census already independently resolved; no extension')
    else: need(n==960 and not umarker.exists(),'not a finished exhausted uniform source')
    return base,u,receipt


def replay_extension(folder):
    marker=folder/'complete.toml'; need(marker.is_file(),'incomplete adaptive census: complete.toml absent')
    uniform=folder/'uniform'; need((uniform/'node-sha256.tsv').is_file(),'missing captured uniform receipt')
    base,u,receipt=extension_source(uniform); n=len(base)
    slots={}; reports={}
    for f in folder.iterdir():
        if f.name in ('uniform','extra-sha256.tsv','complete.toml'):continue
        m=re.fullmatch(r'(extra|round)_(0|[1-9][0-9]*)\.toml',f.name)
        need(m is not None,'unexpected adaptive inventory: '+f.name)
        (slots if m[1]=='extra' else reports)[int(m[2])]=f
    cnt=len(slots); w=filebytes(folder/'extra-sha256.tsv'); proof=decode_witness(w)
    need(0<cnt<=384 and set(slots)==set(range(1,cnt+1))==set(proof),'missing, duplicate or excessive adaptive nodes')
    N=n*Q; samples={int(a*n//960)*Q:p for a,p in base.items()}; serial=0; old=None; rounds=[]
    files={'uniform-inventory':u['inventory_sha256'],'uniform-witness':u['witness_sha256'],'extra-sha256.tsv':sha256(w).hexdigest()}
    if receipt: files['uniform-endpoint']=receipt
    for j in range(8):
        keys=sorted(samples); stats,ints,peak,resolved,edges=statistics(keys,samples)
        ok=old is not None and old==(True,ints) and resolved
        need(j in reports,'missing adaptive round')
        args=(j,len(keys),resolved,ok,peak,ints)
        files[reports[j].name]=check_report(reports[j],*args)
        rounds.append(dict(level=j,samples=len(keys),columns=stats,producer_gate=ok,resolved=resolved))
        if ok:
            need(j+1==len(reports) and cnt==serial,'additional adaptive nodes or rounds after stopping level')
            files[marker.name]=check_report(marker,*args)
            break
        for i in edges:
            left=keys[i]; right=keys[i+1] if i+1<len(keys) else N; step,rem=divmod(right-left,3)
            need(not rem and step>0,'invalid adaptive depth')
            for tick in (left+step,left+2*step):
                serial+=1
                need(tick not in samples and (960*tick)%N!=0 and serial in slots,
                     'missing or duplicate measured adaptive node')
                path=slots[serial]; data=filebytes(path); h=sha256(data).hexdigest()
                need(h==proof[serial], 'adaptive byte witness mismatch')
                samples[tick]=read_point(data,960*tick/N,path.name); files[path.name]=h
        old=(resolved,ints)
    else: raise ValueError('triadic extension did not obtain two independently resolved meshes')
    inventory=sha256(''.join(f'{k}\t{v}\n' for k,v in sorted(files.items())).encode()).hexdigest()
    return {960*t/N:p for t,p in samples.items()},dict(native_nodes=len(samples),uniform_nodes=n,extra_nodes=serial,
        witnessed_nodes=len(samples),uniform_source=u,rounds=rounds,inventory_sha256=inventory,
        witness_sha256=files['extra-sha256.tsv'],maximum_action_error=max(p.action for p in samples.values()),
        maximum_parity_leak=max(p.parity for p in samples.values()))
