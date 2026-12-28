import csv, math, hashlib
from pathlib import Path
from decimal import Decimal as D, getcontext
getcontext().prec=70
pi=D("3.141592653589793238462643383279502884197169399375105820974944592307816")
names=sorted(x.name for x in Path('case33-baseline').glob('*.csv'))
assert len(names)==7
for name in names:
    frozen=Path('case33-baseline',name)
    patched=Path('case33-patched',name)
    same=frozen.read_bytes()==patched.read_bytes()
    print(name,same,hashlib.sha256(patched.read_bytes()).hexdigest())
    assert same
    if not name.endswith('_conversions.csv'): continue
    for event in csv.DictReader(patched.read_text().splitlines()):
        vectors=[[D(event[point+'_'+comp]) for comp in ('R_m','Z_m','kR_inv_m','kZ_inv_m')] for point in ('incoming','saddle','transmitted')]
        factors=[(d-a)/(b-a) for a,b,d in zip(*vectors) if b!=a]
        eta=D(event['eta2'])
        tau=(-pi*eta).exp()
        beta=(1-tau*tau).sqrt()
        diff=max(abs(tau-D(event["tau"])),abs(beta-D(event["abs_beta"])))
        print('  event',event['conversion_index'],'line fractions',float(min(factors)),float(max(factors)),'amplitude error',float(diff))
        assert min(factors)>1 and max(factors)-min(factors)<D("1e-9")
        assert diff<D("1e-12")
