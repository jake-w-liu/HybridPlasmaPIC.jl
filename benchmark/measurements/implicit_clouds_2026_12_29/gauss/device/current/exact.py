import mpmath as mp
import ast,re,pathlib
mp.mp.dps=95
a=pathlib.Path(__file__).resolve().parent
text=(a/"baseline.txt").read_text(encoding="utf-8")
row=next(line for line in text.splitlines() if line.startswith("res = (n = 9,"))
x=lambda name: [mp.mpf(y) for y in ast.literal_eval(re.search(r"\b"+name+r" = (\[[^\]]*\])",row)[1])]
r,j,e=map(x,["rho","J","E1"])
n=len(r)
dx=mp.mpf(1)/32
wave=[mp.mpf(float(2*mp.pi/(n*dx)))*k for k in range((n+1)//2)]
def angular(t): return mp.e**(2*mp.j*mp.pi*t/n)
def trig_matrix(a):
    return [mp.fsum((a[k]-a[i])*mp.pi*(-1)**(i-k)/(n*dx*mp.sinpi(mp.mpf(i-k)/n)) for k in range(n) if i!=k) for i in range(n)]
def spectral(a):
    c=[mp.fsum(a[j]*angular(-j*k) for j in range(n))/n for k in range((n+1)//2)]
    return [mp.fsum([2*mp.re(mp.j*wave[k]*c[k]*angular(i*k)) for k in range(1,len(wave))]) for i in range(n)]
for D in (trig_matrix,spectral):
    residuals=(max(abs(u+v) for u,v in zip(D(j),r)),max(abs(u-v) for u,v in zip(D(e),r)),max(abs(u+v) for u,v in zip(e,j)))
    print(D.__name__,"solutions in multiples of binary64 epsilon",*(mp.nstr(x,30) for x in residuals))
    assert 469<residuals[0]<470 and residuals[1]<mp.mpf("1e-9") and residuals[2]<15
assert mp.mpf(re.search(r"reported = ([^,]+)",row)[1])<195
print("direct continuity > 469 eps; observed receipt < 195 eps; allowed 256 eps.")
