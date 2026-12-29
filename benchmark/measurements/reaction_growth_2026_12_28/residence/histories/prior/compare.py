from pathlib import Path
import re,statistics,csv
P=Path(__file__).parent
def read(path):
    out={}
    for line in path.read_text(encoding='utf-8').splitlines():
        m=re.match(r'(\w+)\s+([\d.]+) ms\s+([\d.]+) MB\s+(\d+) created\s+(\d+) removed',line)
        if m:
            name,_,_,born,lost=m.groups()
            out[name]={'births':int(born),'removed':int(lost)}
        if not line.startswith('(name = :'):continue
        name=re.search(r':(\w+),', line).group(1)
        v=out[name]
        samples=[(float(t),int(b)) for t,b in re.findall(r'\(ms = ([\d.eE+-]+), bytes = (\d+)\)',line)]
        if 'setup =' in line:
            assert len(samples)==7
            v['setup_ms'],v['setup_bytes']=samples[0]
            v['median_step_ms']=statistics.median(s[0] for s in samples[1:6])
            v['min_step_bytes']=min(s[1] for s in samples[1:6])
            v['sum_step_ms']=sum(s[0] for s in samples[1:6])
            v['sum_step_bytes']=sum(s[1] for s in samples[1:6])
            v['diag_ms'],v['diag_bytes']=samples[-1]
        else:
            v['save_ms'],v['save_bytes']=samples[0]
            v['load_ms'],v['load_bytes']=samples[1]
            v['file_bytes']=int(re.search('file_bytes = (\\d+)',line).group(1))
            v['running_peak_bytes']=int(re.search('peak_bytes = (0x[0-9a-f]+)',line).group(1),16)
    assert len(out)==18
    return out
a,b=read(P/'r532before.txt'),read(P/'r532after.txt')
assert list(a)==list(b)
rows=[]
for name in a:
    row={'model':name}
    for k in a[name]:
        x,y=a[name][k],b[name][k]
        row[k+'_before']=x
        row[k+'_after']=y
        if k in ('births','removed','file_bytes'):assert x==y,(name,k,x,y)
        if x:row[k+'_ratio']=y/x
    rows.append(row)
with (P/'metrics.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,lineterminator="\n",fieldnames=list(dict.fromkeys(k for row in rows for k in row))); w.writeheader(); w.writerows(rows)
for k in a['none']:
    data=[(row[k+'_ratio'],row['model']) for row in rows if k+'_ratio' in row]
    print(k, f"{sum(v[k] for v in a.values()):.4f} -> {sum(v[k] for v in b.values()):.4f}", f"median {statistics.median(x for x,_ in data):.4f} max {max(data)}", [n for x,n in data if x>1.5])
print('Peak bytes',*(max(v["running_peak_bytes"] for v in z.values()) for z in (a,b)))
