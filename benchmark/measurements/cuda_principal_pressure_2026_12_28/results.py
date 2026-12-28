from pathlib import Path
import re, math, cmath
root=Path(__file__).parent
for src in ("mix3.txt","latest641.txt","integrated6.txt","probes876.txt","probes87641.txt"):
    print(src)
    s=(root/src).read_text(encoding='utf8')
    for kind in ("none","constant","spitzer"):
        vals=[float(re.search('worst_eps = ([^,]+)',l).group(1)) for l in s.splitlines() if "cap = :"+kind in l]
        if vals: print(kind,max(vals))
    errs=[float(x) for l in s.splitlines() if l.startswith("(wave = ") for x in re.search(r"orders = \[([^\]]+)\]",l).group(1).split(',')]
    polys=[float(x) for l in s.splitlines() if l.startswith("(wave = ") for x in re.search(r"polynomial_eps = \[([^\]]+)\]",l).group(1).split(',')]
    if errs: print("wave",len(errs),min(errs),max(errs),max(polys),sum(1 for v in errs if v<3.7))
    print([line[:113] for line in s.splitlines() if "Test Failed" in line or "Error During" in line or "LoadError" in line][:12])
z=-math.pi**2/64-1j*math.pi/2
step=lambda u:1+u*(1+u*(0.5+u*(1/6+u/24)))
err=[max(abs((step(z/n)**n-cmath.exp(z)).real),abs((step(z/n)**n-cmath.exp(z)).imag))/4 for n in (1,2,4,8)]
print("independent oblique spectral exact polynomial",err,[math.log2(a/b) for a,b in zip(err,err[1:])])
