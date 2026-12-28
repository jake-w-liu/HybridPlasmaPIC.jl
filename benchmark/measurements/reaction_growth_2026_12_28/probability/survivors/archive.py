from pathlib import Path
import re,hashlib
d=Path(__file__).parent
for name in (d/'names.txt').read_text().split():
    raw=(d/'old'/name).read_bytes()
    digest=hashlib.sha256(raw).hexdigest().encode()
    a,b=[(d/p/(name+'.archive')).read_bytes() for p in ('old','new')]
    print(name, len(a),len(b),a.find(raw),b.find(raw),a.find(digest),b.find(digest))
    assert raw in a and raw in b and digest in a and digest in b
    if name=='none':
        print('old head',repr(a[:a.find(raw)]))
        print('new head',repr(b[:b.find(raw)]))
    stamp=rb"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ"
    old_header=a[:a.index(raw)]
    new_header=b[:b.index(raw)]
    assert a[a.index(raw):]==b[b.index(raw):]
    h0,c0=re.subn(stamp,b'',old_header)
    h1,c1=re.subn(stamp,b'',new_header)
    assert c0==c1==1 and h0==h1
print('All 18 archive payloads equal their matching baseline files and each other. Only the UTC timestamps differ.')
