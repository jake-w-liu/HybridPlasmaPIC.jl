"""Verify histories and resource screens from raw serial benchmark records."""
from pathlib import Path
import hashlib
import csv
import re
from statistics import median

HERE = Path(__file__).resolve().parent
EXPECTED = tuple("none gas table streams finite_mass warm_gas cells moving_cells warm_cells moving_warm_cells elastic elastic_gas equal_pairs unequal_pairs atoms mixed_atoms atoms_in_cells atoms_on_paths".split())

def log(name, exit_code=0):
    data = (HERE/(name+'.txt')).read_text('utf-8')
    assert data.rstrip().endswith(f'exit = {exit_code}')
    assert 'BLAS.get_num_threads() = 1' in data and 'FFTW.get_num_threads() = 1' in data
    return data

def histories(text, names=EXPECTED):
    replayed = re.findall(r'^(\w+) repeated the next step from the checkpoint and the archive$', text, re.M)
    assert tuple(replayed) == tuple(names), replayed
    return len(replayed)

def metrics(text):
    entries={}
    for row in text.splitlines():
        if not row.startswith('(name = :'):
            continue
        name = row[9:row.index(',')]
        fields=entries.setdefault(name, {})
        pairs = [(float(x),int(y)) for x,y in re.findall(r'\(ms = ([\d.e+-]+), bytes = (\d+)\)',row)]
        if 'setup =' in row:
            assert len(pairs)==7
            fields['setup']=pairs[0]
            fields['diagnostics']=pairs[-1]
            fields['step']=(median(x[0] for x in pairs[1:-1]),min(x[1] for x in pairs[1:-1]))
        if 'save =' in row:
            assert len(pairs)==2
            fields['save'],fields['load']=pairs
            fields['file']=int(re.search(r'file_bytes = (\d+)',row)[1])
            fields['peak']=int(re.search(r'peak_bytes = (\w+)',row)[1],0)
    assert tuple(entries) == EXPECTED
    totals=tuple(sum(map(int,re.findall(r,text))) for r in (r'(\d+) created',r'(\d+) removed',r'file_bytes = (\d+)'))
    assert totals==(14939,2746,147575232), totals
    print("births, removals, raw bytes, peak",*totals,max(x["peak"] for x in entries.values()))
    return entries

def compare():
    parent=metrics(log("initial"))
    candidate=metrics(log("candidate"))
    histories(log("candidate"))
    for name in EXPECTED:
        assert parent[name]['file'] == candidate[name]['file']
    out = ['model\toperation\tparent_ms\tcandidate_ms\ttime_ratio\tparent_bytes\tcandidate_bytes\tallocation_ratio']
    for part in ('setup','step','diagnostics','save','load'):
        tr,br=[],[]
        for name in EXPECTED:
            before,x=parent[name][part]
            after,y=candidate[name][part]
            tr.append(after/before)
            br.append(y/x)
            if tr[-1]>1.5 or br[-1]>1.5:
                print("OBSERVATION", name,part,round(tr[-1],4),round(br[-1],4))
            out.append('\t'.join(map(str,(name,part,before,after,tr[-1],x,y,br[-1]))))
        print(part,"ratio of times across models, min/median/max",min(tr),median(tr),max(tr),
              "max allocation ratio",max(br))
    return "\n".join(out)+"\n"

def repeated(text):
    histories(text)
    samples = {}
    for line in text.splitlines():
        row = line.split('\t')
        if len(row) != 14 or row[0] == 'name':
            continue
        name, i = row[:2]
        batch = samples.setdefault(name, [])
        assert len(batch)+1 == int(i)
        batch.append([float(x) for x in row[2:-1]]+[int(row[-1],0)])
    assert tuple(samples) == EXPECTED
    assert all(len(rows) == 7 for rows in samples.values())
    return samples

def repeattable():
    parent = repeated(log("repeat-prior"))
    after = repeated(log("repeat-after"))
    out = ['model\toperation\tparent_ms\tcandidate_ms\ttime_ratio\tparent_bytes\tcandidate_bytes\tallocation_ratio']
    print("seven warm samples each, reverse revision order")
    for i, op in enumerate(('setup','diagnostics','save','load','step_after_load')):
        j = 2*i
        tr, br = [], []
        for name in EXPECTED:
            a, b = parent[name], after[name]
            assert len({x[-2] for x in a+b}) == 1
            ms = [median(x[j] for x in rows) for rows in (a,b)]
            mem = [min(int(x[j+1]) for x in rows) for rows in (a,b)]
            tr.append(ms[1]/ms[0])
            br.append(mem[1]/mem[0])
            if tr[-1]>1.5 or br[-1]>1.5:
                print("OBSERVATION", name,op,round(tr[-1],4),round(br[-1],4))
            out.append('\t'.join(map(str,(name,op,*ms,tr[-1],*mem,br[-1]))))
        print(op, "ratios of time, min/median/max",min(tr),median(tr),max(tr),
              "max allocation ratio",max(br))
    return '\n'.join(out)+'\n'

def quietdata(text, count):
    each=count//2
    assert len(re.findall(rf"Quiet 1/8-cell transport at model scale +\| +{each} +{each} ",text))==2
    runs = {}
    for row in text.splitlines():
        match = re.search(r"\(moments = (false|true), j = (\d+),",row)
        if match is None:
            continue
        mode = 'cold_bath' if match[1] == 'true' else 'stock'
        i = int(match[2])
        records = runs.setdefault(mode,{})
        assert i == len(records)+2
        rec = records[i] = {}
        for op,ms,mem,gc in re.findall(r"(\w+) = \(ms = ([\d.e+-]+), bytes = (\d+), gc = ([\d.e+-]+)\)",row):
            rec[op]=(float(ms),int(mem),float(gc))
        if i in (3,6,12,24,48):
            assert row.startswith("SAMPLE ") and len(rec) == 6
            rec["memory"] = tuple(int(x,0) for x in re.findall(r"(?:raw_bytes|archive_bytes|state_bytes|heap|peak) = (\w+)",row))
            assert len(rec["memory"]) == 5
        else:
            assert list(rec)==['advance']
    assert tuple(runs) == ('stock','cold_bath')
    assert all(len(t)==47 for t in runs.values())
    return runs

def quiettable():
    parent, after = quietdata(log('quiet-parent'),60),quietdata(log('quiet-after'),150)
    out = ['model\toperation\tparent_ms\tcandidate_ms\ttime_ratio\tparent_bytes\tcandidate_bytes\tallocation_ratio\tobservations\ttime_above_1.5\tbytes_above_1.5']
    for name in parent:
        for op in ('advance','diagnostics','save','raw_load','archive','archive_load'):
            a,b = [[r[op] for r in side[name].values() if op in r] for side in (parent,after)]
            assert len(a) == len(b) == (47 if op=='advance' else 5)
            times = [median(x[0] for x in r) for r in (a,b)]
            mem = [min(x[1] for x in r) for r in (a,b)]
            totals = [sum(y[i]>1.5*x[i] for x,y in zip(a,b)) for i in (0,1)]
            ratios = times[1]/times[0], mem[1]/mem[0]
            print(name,op,'ratios',*map(lambda x:round(x,4),ratios),'above 1.5',*totals,'of',len(a))
            out.append('\t'.join(map(str,(name,op,*times,ratios[0],*mem,ratios[1],len(a),*totals))))
        for j in (3,6,12,24,48):
            x,y = (s[name][j]['memory'] for s in (parent,after))
            assert x[:2] == y[:2]
            print(name,j,'raw bytes, archive bytes, state bytes, live heap, peak',x,y)
    return '\n'.join(out)+'\n'


def screen(label,names,extra=False):
    text = log(label)
    assert text.count('matched = true') == len(names)+int(extra)
    assert 'Threads.nthreads() = 1' in text
    assert 'VERSION = v"1.13.5"' in text
    rows, summaries = {}, {}
    for line in text.splitlines():
        sample=re.match(r"\(name = :(\w+), kind = :(\w+), k = (\d+), before = \(ms = ([\d.e+-]+), bytes = (\d+), gc_ms = ([\d.e+-]+)\), after = \(ms = ([\d.e+-]+), bytes = (\d+), gc_ms = ([\d.e+-]+)\)",line)
        if sample:
            n,k,j,*data=sample.groups()
            pairs=rows.setdefault((n,k),[])
            assert int(j)==len(pairs)+1
            pairs.append(list(map(float,data)))
        elif line.startswith('SUMMARY '):
            m=dict(re.findall(r"(\w+) = :?([\w.e+-]+)",line))
            n,k=m['name'],m['kind']
            pairs=rows[n,k]
            assert len(pairs)==11
            a,ba,gca,b,bb,gcb=zip(*pairs)
            rm=median(b)/median(a)
            mp=median(y/x for x,y in zip(a,b))
            ok=min(rm,mp)>1.5 if k=='double' else max(rm,mp)<=1.5
            assert (float(m['rm']),float(m['mp']))==(rm,mp)
            assert (float(m['first_ms']),float(m['second_ms']))==(median(a),median(b))
            assert (int(m['bytesA']),int(m['bytesB']))==(min(ba),min(bb))
            assert m['screen']==str(ok).lower()
            summaries[n,k] = rm,mp,min(bb)/min(ba),ok
            if not ok:
                print("MISSED",n,k,'rm',rm,'mp',mp,'gc payments',sum(x>0 for x in gca),sum(x>0 for x in gcb))
    required={(n,k) for n in names for k in ("same","double","changed")}
    if extra:
        required.update((("bath_40","same"),("bath_40","double")))
        assert re.search(r"Paired cold model observations +\| +41 +41 ",text)
    assert set(rows)==set(summaries)==required
    print(label,'passed',sum(r[-1] for r in summaries.values()),'of',len(summaries))
    changed = [v for (n,k),v in summaries.items() if k=='changed']
    print("max changed rm, mp and bytes",*(max(r[i] for r in changed) for i in range(3)))

def hashes():
    with (HERE/'fixtures.tsv').open(encoding='utf-8') as f:
        data=list(csv.DictReader(f,delimiter='\t'))
    assert len(data)==len({row["record"] for row in data})==84
    primary={n+ext for n in EXPECTED for ext in ('','.next','.diagnostics')}
    quiet={f"{name}_{n}{ext}" for name in ('stock','bath') for n in (3,6,12,24,48) for ext in ('','.next','.diag')}
    legacy={n+ext for n in EXPECTED[-6:] for ext in ('','.next','.diagnostics')}
    assert {row["record"] for row in data}==primary|quiet
    for row in data:
        assert re.fullmatch("[0-9a-f]{64}",row["parent"])
        assert row["parent"]==row["candidate"]
        assert row["legacy"]==(row["parent"] if row["record"] in legacy else '-')
    print('matching serialized artifacts',len(data),'of which matched to 281dabe9',len(legacy))

def cases():
    digest='86e1aa85ae0b84130216be798e44627dc57a57089e199f0a1fcefaef8ca097d0'
    for threads,label in ((1,'single'),(4,'threaded')):
        data=log(f"case49-{threads}")
        assert f"Threads.nthreads() = {threads}" in data
        assert "(rows = 64, successes = 64, seconds = " in data
        report=(HERE/f"score-{label}.txt").read_text("utf-8")
        assert "Independent expected-value checks 64" in report
        assert "Independent Bernoulli deviations 16" in report
        assert "All 3 measured avalanche level balances exact" in report
        assert report.rstrip().endswith('exit = 0')
        table=(HERE/f"case49-{threads}.tsv").read_text("utf-8")
        assert hashlib.sha256(table.replace("\t",",").encode()).hexdigest()==digest
        rows=list(csv.DictReader(table.splitlines(),delimiter="\t"))
        assert len(rows)==len({x['metric'] for x in rows})==64
        assert all(x['status']=='pass' and 0<=float(x['error'])<=float(x['tolerance']) for x in rows)
        print("Case 49, threads",threads,len(rows),"exact rows, normalized CSV SHA-256",digest)

def additional():
    targets = {
        ("gas","setup"), ("moving_warm_cells","setup"), ("mixed_atoms","setup"),
        ("warm_cells","diagnostics"), ("atoms_on_paths","diagnostics"), ("elastic","load"),
        ("atoms","setup"), ("atoms_on_paths","setup"), ("moving_cells","load"),
        ("moving_cells","step_after_load"), ("warm_cells","step_after_load")
    }
    actual = set()
    for name in ("models.tsv","repeated.tsv"):
        with (HERE/name).open(encoding="utf-8") as f:
            for row in csv.DictReader(f,delimiter="\t"):
                if float(row["time_ratio"])>1.5 or float(row["allocation_ratio"])>1.5:
                    actual.add((row["model"],row["operation"]))
    assert actual == targets

    def parse(text):
        samples = {}
        for line in text.splitlines():
            row = line.split("\t")
            if len(row) != 15 or row[0]=="model":
                continue
            rows = samples.setdefault(row[0],[])
            assert len(rows)+1 == int(row[1])
            rows.append([float(x) for x in row[2:-1]]+[int(row[-1],0)])
        assert set(samples)=={n for n,k in targets}
        assert all(len(rows)==13 for rows in samples.values())
        return samples

    prior,candidate = parse(log("followup-prior")),parse(log("followup-after"))
    head = ["model","operation","target","parent_ms","candidate_ms","time_ratio",
            "parent_bytes","candidate_bytes","allocation_ratio","parent_gc_ms","candidate_gc_ms",
            "collections_parent","collections_candidate"]
    out = ['\t'.join(head)]
    flags = extra = 0
    print("13 trials per model, collection time included")
    for model in prior:
        a,b=prior[model],candidate[model]
        for i,op in enumerate(('setup','load','diagnostics','step_after_load')):
            targeted=(model,op) in targets
            median_times=[median(x[3*i] for x in group) for group in (a,b)]
            bytes_used=[min(int(x[3*i+1]) for x in group) for group in (a,b)]
            gt=[median(x[3*i+2] for x in group) for group in (a,b)]
            payments=[sum(x[3*i+2]>0 for x in group) for group in (a,b)]
            tr,br=median_times[1]/median_times[0],bytes_used[1]/bytes_used[0]
            if model=="moving_warm_cells" and op=="diagnostics":
                net=[median(x[3*i]-x[3*i+2] for x in group) for group in (a,b)]
                print("Moving warm cell diagnostics less per-trial GC for context only",*net)
            if max(tr,br)>1.5:
                flags+=targeted
                extra+=not targeted
            if targeted or max(tr,br)>1.5:
                print("target" if targeted else "other",model,op,round(tr,4),round(br,6),
                      "MS",*median_times,"GC",*gt,"paid",*payments)
            out.append("\t".join(map(str,(model,op,int(targeted),*median_times,tr,*bytes_used,br,*gt,*payments))))
    print("follow-up above 1.5",flags,"of",len(targets),"targets and",extra,"other observations")
    return "\n".join(out)+"\n"


def ledger():
    flags = {"held":1, "saves":1}
    rows = {}
    for row in (HERE/"exits.txt").read_text("utf-8").splitlines():
        label,code = re.match(r"^(\S+) exit=(-?\d+) ",row).groups()
        assert label not in rows and int(code) == flags.get(label,0)
        rows[label] = int(code)
        raw = (HERE/(label+".txt")).read_text("utf-8")
        assert raw.rstrip().endswith("exit = "+code)
        if "--compiled-modules=existing" in raw:
            minimum = 12 if label in ("repeat-after","repeat-prior","charged","registry36","format-followup","followup-prior","followup-after") else 9
            assert int(re.search(r"free_kib=(\d+)",raw)[1])>minimum*1024**2
            assert "--startup-file=no" in raw and "--heap-size-hint=1500M" in raw
            version = 6 if label in ("compatibility","writers36","registry36") else 5
            assert f'VERSION = v"1.13.{version}"' in raw
            assert "BLAS.get_num_threads() = 1" in raw and "FFTW.get_num_threads() = 1" in raw
            assert f"Threads.nthreads() = {4 if label=='case49-4' else 1}" in raw
    assert set(rows)==set("""initial survivors-old paired-em-parent replay-em-parent candidate fresh
        compatibility threshold-reference passage-reference quiet-parent quiet-after case49-1
        case49-4 score-single score-threaded survivor1 survivor4 format-final writers archived-charged
        writers36 saves held format-observer held-fixed saves-fixed repeat-after repeat-prior
        charged passage-score charged-score registry36 format-followup followup-prior followup-after""".split())
    print(len(rows),"recorded trials, including",len(flags),"discarded observer trials")

def checkdata():
    ledger()
    assert re.search(r"HybridPlasmaPIC +\| +7436 +7436 ",log("registry36"))
    with (HERE/"sources.tsv").open(encoding="utf-8") as f:
        entries=list(csv.DictReader(f,delimiter='\t'))
    changes={row["path"]:row["candidate_sha256_lf"] for row in entries
             if row["parent_sha256_lf"]!=row["candidate_sha256_lf"]}
    assert changes=={
        "src/integrators/ionizing_es_cell_reservoir.jl":"5bd88f8fba29a23729f8cf4e228c7835c9de3234529da98342d2de6e33808a40",
        "test/integrators/ionizing_es_cell_stock.jl":"07ac2ca558d6ec04a902b4f0189f5ae14a61b990b68d0bdfdeff3b4d48b926c8",
    }
    hashes()
    cases()
    for writer in ("writers","writers36"):
        assert re.search(r"Refuse reversed drift before replacing valid files +\| +96 +96 ",log(writer))
        assert re.search(r"Concrete cell statistics and validation +\| +48 +48 ",log(writer))
        assert log(writer).count("preserved = 2")==8
        print(writer,"writer checks",96,"inference and validation checks",48)
    for label in ("archived-charged","charged-score"):
        report=(HERE/f"{label}.txt").read_text("utf-8")
        assert "Validated 320 nonlinear slot observations" in report
        assert "Validated 8192 first-passage samples" in report
        assert report.rstrip().endswith("All post-run checks passed\nexit = 0")
    with (HERE/"charged-files.tsv").open(encoding="utf-8") as f:
        observed=list(csv.DictReader(f,delimiter="\t"))
    assert len(observed)==len({row['path'] for row in observed})==7
    assert all(row["expected"]==row["actual"] for row in observed)
    print("Charged study repeated",len(observed),"exact digests")
    assert re.search(r"Guard incompatible historical RNG before publication +\| +72 +72 ",log("compatibility"))
    print("exact leaf comparisons, earlier and fresh ES", histories(log("candidate")),histories(log("fresh")))
    paired=('pair_line','pair_plane','pair_box')
    for filename in ("replay-em-parent","compatibility"):
        print(filename, histories(log(filename),paired))
    assert log("compatibility").count("refused 1.13.5 RNG on 1.13.6 with state intact")==18
    for title,n in (('paired EMPIC independent study',3788),('Charged mixed threshold controls',18),
                    ('Paired nonzero supply at exact current cancellation',170)):
        assert re.search(rf'{title} +\| +{n} +{n} ',log('fresh'))
        print(title,n)
    for filename,fn in (('models',compare),('quiet',quiettable),('repeated',repeattable),('followup',additional)):
        result=fn()
        assert result==(HERE/(filename+'.tsv')).read_text('utf-8')
    for calls in (1,4):
        screen(f"survivor{calls}",EXPECTED[-6:])
    failed = log("saves",exit_code=1)
    assert "Detected access to binding" in failed and "37 passed, 4 failed" in failed
    probe = log("held",exit_code=1)
    assert "4 passed, 1 failed" in probe and "diff = [:species, :E, :ne]" in probe
    assert probe.count("final = false")==1 and probe.count("final = true")==3
    print("Original observation failures retained, 4 paired, 1 isolated")
    restored = log("held-fixed")
    assert restored.count("initial = true, final = true")==4
    assert re.search(r"independent snapshots +\| +10 +10 ",restored)
    assert "WARNING:" not in log("saves-fixed")
    screen("saves-fixed",("stock_3","bath_3","bath_24","bath_48"),extra=True)

if __name__ == '__main__':
    checkdata()
