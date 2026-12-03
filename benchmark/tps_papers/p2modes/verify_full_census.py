"""Independent native bounded-count certificate. No solver, fitting, or archive fallback.

Full verification returns zero and may atomically publish a new JSON. Audit-prefix
returns 3 for a valid *incomplete* diagnostic and cannot publish a certificate.
"""
import argparse
from collections import Counter
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np
from census_replay import ABS, RAT, BOUNDS, SECTORS, MODELS, LIMIT, finite, need, phase, replay, turns
from census_extension_replay import replay_extension
from live_blocks import manifest, checked, BASIS, MANIFEST
from verify import checkpoint, check_mode


REF = {'em':'coupled/dilute8p6_A010_EM_BOUNDED_CERTIFIED_COUNT',
       'es':'coupled/dilute8p6_A010_ES_BOUNDED_COUNT',
       'ratio':'exterior/DILUTE8P6_A010_COMMON_NETWORK_RATIO_COUNT'}
TAUS = {'mirror':('tau0',0.), 'delayed':('tau178',1.78)}


class Release:
    def __init__(self, root):
        self.root=Path(root); self.catalog=manifest(self.root); self.files={}

    def data(self, name):
        self.files[name]=self.catalog[name]
        return checked(self.root/name,self.files[name])

    def record(self, name):
        return json.loads(self.data('research_v4/'+name+'.json'))


def pair(x,label):
    need(isinstance(x,list) and len(x)==2,'missing phase/logabs pair: '+label)
    return tuple(finite(v,label) for v in x)


def ref_values(row, case):
    if case in ('em','es'):
        return {f'{case}:{s}':pair(row['boundary_logdet'] if s=='boundary' else
                                   row['sectors'][s]['logdet'],s) for s in SECTORS}
    result={}
    for m,(tag,delay) in TAUS.items():
        d=row['networks'][tag]
        need(d['reflection_X']==-.9 and d['return_delay']==delay,'wrong archived network')
        for s in SECTORS:
            if s=='boundary':
                original=pair(row['physical_boundary_logdet'],s); absolute=pair(d['boundary_logdet'],s)
                rel=(phase(absolute[0]-original[0]),absolute[1]-original[1])
            else:
                base=row['paired_physical_assembly']['sectors'][s]
                original=pair(base['logdet'],s); item=d['sectors'][s]; rel=pair(item['logdet_ratio'],s)
                # Eight adaptive ratio points have a paired physical determinant
                # and an independently measured ratio, not a redundant absolute.
                absolute=(phase(original[0]+rel[0]),original[1]+rel[1])
                if 'controlled_logdet' in item:
                    p,x=pair(item['controlled_logdet'],s)
                    need(abs(phase(p-absolute[0]))<1e-8 and abs(x-absolute[1])<1e-8,
                         'inconsistent archived direct/ratio logdet')
            result[f'em:{s}']=original; result[f'{m}:{s}']=absolute; result[f'{m}/em:{s}']=rel
    return result


def perimeter(xy):
    g0,g1,w0,w1=BOUNDS; x,y=xy; zero=lambda n:abs(n)<1e-14
    need(g0-1e-14<=x<=g1+1e-14 and w0-1e-14<=y<=w1+1e-14,'outside reference rectangle')
    if zero(y-w0): return (x-g0)/(g1-g0)
    if zero(x-g1): return 1+(y-w0)/(w1-w0)
    if zero(y-w1): return 2+(g1-x)/(g1-g0)
    if zero(x-g0): return 3+(w1-y)/(w1-w0)
    raise ValueError('reference coordinate not on rectangle')


def release_curves(rel):
    tables={}; counts={}
    for case,filename in REF.items():
        j=rel.record(filename)
        need(j['complete'] is True and tuple(j['bounds'])==BOUNDS,'incomplete or different reference count')
        meta=j['metadata']; res=meta['resolution']
        need(meta['electrostatic'] is (case=='es') and (res['n'],res['degree'],res['cold_nx'])==(24,5,32),
             'wrong reference physics/resolution')
        if case=='ratio':
            need(j['reflection_X']==-.9 and j['networks']=={'tau0':0.,'tau178':1.78} and
                 j['basis_sha256']==rel.catalog[BASIS] and j['baseline_sha256']==rel.catalog['research_v4/'+REF['em']+'.json'],
                 'wrong baseline, projector or phase pair')
        data={tuple(p['lambda']):ref_values(p,case) for p in j['points'].values()}
        need(len(data)==len(j['points']),'duplicated reference point')
        xy=[tuple(q) for q in j['accepted_contour_nodes']]; t=[perimeter(q) for q in xy]
        need(t[0]==0 and all(b>a for a,b in zip(t,t[1:])) and set([0.,1.,2.,3.])<=set(t),
             'reference contour does not close in CCW order')
        keys=RAT if case=='ratio' else tuple(f'{case}:{s}' for s in SECTORS)
        for key in keys:
            s=key.split(':')[1]; w=turns([data[q][key][0] for q in xy]); n=w['integer']; counts[key]=n
            if case=='ratio':
                m=key.split('/')[0]; tag=TAUS[m][0]; row=j['accepted_counts'][tag+':'+s]
                expected=row['ratio_integer']; total=counts['em:'+s]+n; counts[m+':'+s]=total
                need(total==j['controlled_counts'][tag][s]==row['controlled_integer'] and
                     row['baseline_integer']==counts['em:'+s], 'inconsistent archived controlled count')
            else: row=j['accepted_counts'][s]; expected=row['integer']
            need(type(expected) is int and n==expected and w['max_arc_rad']<LIMIT and
                 abs(w['max_arc_rad']-row['maximum_phase_increment'])<2e-11,'archived winding disagrees: '+key)
        if case!='ratio':
            need(counts[case+':boundary']==0 and sum(counts[f'{case}:{s}'] for s in ('-1','1'))==j['bounded_physical_poles'],
                 'wrong archived open physical total')
        tables[case]=data
    return tables,counts


def cross_samples(points,tables,full):
    out={}; matched=set()
    for case,table in tables.items():
        common=[]; phase_error=abs_error=0.; comparisons=0
        for addr,p in points.items():
            q=[xy for xy in table if max(abs(a-b) for a,b in zip(xy,p.xy))<5e-14]
            if not q: continue
            need(len(q)==1,'ambiguous shared frequency')
            common.append(addr); matched.add(addr)
            for k,(a,x) in table[q[0]].items():
                b,y=p.values[k]; dp=abs(phase(a-b)); dx=abs(x-y)
                need(dp<1e-8 and dx<1e-8, f'shared physical logdet mismatch {k} at {q[0]}: {dp}/{dx}')
                comparisons+=1; phase_error=max(phase_error,dp); abs_error=max(abs_error,dx)
        if full: need({0,96,480,576}<=set(common),'missing shared reference corners: '+case)
        out[case]=dict(shared_coordinates=len(common), comparisons=comparisons,
                       max_phase_error_rad=phase_error,max_log_magnitude_error=abs_error)
    return dict(unique_shared_coordinates=len(matched), comparisons=out)


def cross_poles(rel):
    """Count individually identified *archived* roots strictly inside the rectangle.

    Distinct from evaluating a contour, and never a source for any native node.
    Phase identification uses the actual full current and frozen port coordinates.
    """
    records=[]; counts=Counter(); seen={m:[] for m in MODELS}
    with np.load(io.BytesIO(rel.data(BASIS)),allow_pickle=False) as f:
        bases={face:f[face+'_polarization'] for face in ('left','right')}
    g0,g1,w0,w1=BOUNDS
    for m in MODELS:
        kind='es' if m=='es' else 'em'; net=m if m in TAUS else 'open'
        roots=[(s,checkpoint('coarse',s,kind,net)) for s in (-1,1)]
        if m=='em': roots.append((-1,'coupled/dilute8p6_A010_competitor_MINUS0850'))
        elif m=='es': roots.extend([(-1,'physics/A010_ES_COMPETITOR_MINUS0850'),(1,'physics/A010_ES_COMPETITOR_PLUS0825')])
        else: roots.append((-1,'exterior/DILUTE8P6_A010_LOWER_MINUS_COARSE_COMMON_X_'+('T0000' if m=='mirror' else 'T1780')))
        for s,name in roots:
            with np.load(io.BytesIO(rel.data('research_v4/'+name+'.npz')),allow_pickle=False) as a:
                meta=(json.loads(str(a['metadata_json'].item())) if 'metadata_json' in a else rel.record(name)['metadata'])
                need(meta['parity']==s and meta['electrostatic'] is (kind=='es') and
                     (meta['resolution']['n'],meta['resolution']['degree'])==(24,5),'wrong pole metadata: '+name)
                z=complex(a['lambda_value'].item()); res=finite(a['residual'].item(),name)
                need(g0<z.real<g1 and w0<z.imag<w1 and 0<=res<1e-8,'unbounded or unconverged pole: '+name)
                need(all(abs(z-z2)>1e-8 for z2 in seen[m]),'duplicate interior pole: '+name)
                seen[m].append(z); c=a['current']; need(c.shape==(432,) and np.isfinite(c).all() and
                    abs(np.linalg.norm(c)-1)<1e-8,'invalid current for interior pole: '+name)
                c=c.reshape(3,24,6); flip=s*np.array([-1,1,1])[:,None,None]*(-1.)**np.arange(6)*c[:,::-1,:]
                need(np.linalg.norm(c-flip)<1e-8,'wrong pole current parity: '+name)
                if m in TAUS:
                    need(np.array_equal(a['reflections'],[0.,-.9]) and
                         np.array_equal(a['return_delays'] if 'return_delays' in a else [0.,0.],[0.,TAUS[m][1]]),
                         'wrong pole mirror/delay: '+name)
                    for face,base in bases.items():
                        v=a[face+'_polarization'][:,1]; x=base[:,1]
                        need(np.linalg.norm(np.outer(x,x.conj())-np.outer(v,v.conj()))<1e-10,'wrong frozen X projector')
                counts[f'{m}:{s}']+=1; records.append(dict(model=m,parity=s,lambda_value=[z.real,z.imag],residual=res,checkpoint=name))
    return dict(counts=dict(counts), roots=records)


def cross_native_pairs(rel, folder, poles):
    """Additional independent check on the eight fresh coarse tracked modes, not a census."""
    matched=[]
    for model in MODELS:
        kind='es' if model=='es' else 'em'; net=model if model in TAUS else 'open'
        for s in (-1,1):
            row=check_mode(rel.root,rel.catalog,Path(folder)/f'coarse_{s}_{kind}','coarse',s,kind,net)
            z=complex(*row['pole']); candidates=[r for r in poles['roots'] if r['model']==model and r['parity']==s
                                                  and abs(z-complex(*r['lambda_value']))<2e-8]
            need(len(candidates)==1,'missing or ambiguous fresh physical pole: '+model)
            matched.append(dict(model=model,parity=s,lambda_value=row['pole'],reference=candidates[0]['checkpoint'],
                                pole_error=row['pole_error'],full_current_residual=row['full_residual']))
    return matched


def verify(root,folder,*,prefix=False,witness=None,native_modes=None):
    folder=Path(folder)
    if (folder/'uniform').is_dir():
        need(not prefix and witness is None,'adaptive certificates require the complete captured source and extension witnesses')
        pts,report=replay_extension(folder); method='native_uniform_plus_triadic_neighbours'
    else:
        pts,report=replay(folder,prefix=prefix,witness=witness); method='native_uniform'
    rel=Release(root); tables,ref=release_curves(rel)
    shared=cross_samples(pts,tables,not prefix)
    result=dict(schema='p2modes.native-bounded-census.v1',native_method=method,complete=False,
                status='prefix_not_a_certificate',bounds=list(BOUNDS),
                mesh='24 cells, degree 5; CCW closed in gamma+i*omega',native=report,
                archive_shared_samples=shared,archive_manifest_sha256=MANIFEST)
    if not prefix:
        final=report['rounds'][-1]['columns']; ints={k:final[k]['integer'] for k in (*ABS,*RAT)}
        need(ints==ref,'native counts do not equal independently unwound fixed contours')
        poles=cross_poles(rel)
        for k,n in poles['counts'].items(): need(ints[k]==n,'native winding disagrees with distinct bounded roots: '+k)
        result.update(complete=True,status='verified_native_bounded_count',windings=ints,
                      physical_counts={m:sum(ints[m+':'+s] for s in ('-1','1')) for m in MODELS},
                      archive_pole_crosscheck=poles)
        if native_modes is not None:
            result['fresh_tracked_coarse_subset']=cross_native_pairs(rel,native_modes,poles)
    result['reference_sha256']=rel.files
    return result


def publish_new(path,data):
    # Atomic create-only; a late failure or repeated run cannot replace a valid receipt.
    fd,tmp=tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.link(tmp,path)
    finally: Path(tmp).unlink(missing_ok=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path); p.add_argument('census',type=Path)
    p.add_argument('--output',type=Path); p.add_argument('--witness',type=Path)
    p.add_argument('--native-modes',type=Path,help='also verify all eight fresh coarse tracked modes as a subset')
    p.add_argument('--audit-prefix',action='store_true')
    a=p.parse_args(argv)
    try:
        if a.output:
            need(not a.audit_prefix,'no certificate output for a prefix')
            need(not a.output.resolve().is_relative_to(a.archive.resolve()) and
                 not a.output.resolve().is_relative_to(a.census.resolve()),'certificate must be outside its inputs')
        need(not (a.audit_prefix and a.native_modes), 'cross-pole endpoint option is not available for a prefix')
        result=verify(a.archive,a.census,prefix=a.audit_prefix,witness=a.witness,native_modes=a.native_modes)
        data=(json.dumps(result,allow_nan=False,indent=2,sort_keys=True)+'\n').encode()
        if a.output: publish_new(a.output,data)
        else: sys.stdout.buffer.write(data)
        return 3 if a.audit_prefix else 0
    except (OSError,ValueError,TypeError,KeyError,IndexError) as err:
        print('REFUSED native census:',err,file=sys.stderr); return 1


if __name__=='__main__':
    raise SystemExit(main())
