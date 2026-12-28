"""Independent quartic zeros in the local R, Z, phi frame."""
from mpmath import mp
mp.dps = 70
R = mp.mpf(.67)
L = mp.mpf(1.6)
K = mp.mpf(.22/.67)
B0 = mp.mpf(7.9)
q0 = mp.mpf(2.)
e = mp.mpf(1.6022e-19)
eps = mp.mpf(8.8542e-12)
mp0 = mp.mpf(1.6726e-27)
omega = mp.mpf(2*float(mp.pi)*80e6)
scale = mp.mpf(2.9979e8)/omega
psi = mp.mpf(.5*7.9/2*1.6*(.67*(.22/.67))**2)

def validate(target, theta, mode, kphi):
    co, si = mp.cos(theta), mp.sin(theta)
    def flux(rho):
        r,z = R+rho*co, -rho*si
        return mp.sqrt(r*r*z*z/(L*L)+(r*r-R*R)**2/4)/(K*R*R)
    rho = mp.findroot(lambda x:flux(x)-target,(mp.mpf('.02'),mp.mpf('.14')))
    r,z = R+rho*co,-rho*si
    s = flux(rho)
    fac = psi/(K*R**2)**2
    br,bz,bf = 2*fac*r*z/L**2,-fac*(r*r-R*R+2*z*z/L**2),B0*R/r
    field = mp.sqrt(br**2+bz**2+bf**2)
    S,D,P = 1.,0.,1.
    species = ((1e20*(1-s*s)**3,-1,1/1836.),(5.2e19*(1-.7*s*s)**3,1,2.),(2.4e19*(1-.7*s*s)**3,2,3.))
    for n,q,m in species:
        wp = n*(q*e)**2/(m*mp0*eps)
        oc = field*q*e/(m*mp0)
        S += wp/(oc**2-omega**2)
        D += oc/omega*wp/(oc**2-omega**2)
        P -= wp/omega**2
    def matrix(k, size):
        kr,kz = k*co - mode/rho*si, -k*si - mode/rho*co
        u = scale**2*(kr**2+kz**2+kphi**2)
        p = scale*(br*kr+bz*kz+bf*kphi)/field
        t = mp.sqrt(u-p*p)
        # Rotate normal and binormal in their plane along k-perp.
        A = mp.matrix([[p*p-S,-1j*D,-t*p],[1j*D,u-S,0],[-t*p,0,t*t-P]])
        return mp.re(mp.det(A[:size,:size]))
    print(f"s={target} theta={theta} m={mode} kphi={kphi}",mp.nstr([r,z],18))
    for size in (2,3):
        # Recover coefficients from five direct determinants. Use an extra
        # evaluation at the outer end of the launch scan as a cross-check.
        X = [-250,-100,0,100,250]
        coef = mp.lu_solve(mp.matrix([[mp.mpf(x)**i for i in (4,3,2,1,0)] for x in X]),
                           mp.matrix([matrix(mp.mpf(x),size) for x in X]))
        ref = matrix(mp.mpf('-10000'),size)
        assert abs(mp.polyval(coef,-10000)/ref-1)<mp.mpf('1e-55')
        roots = mp.polyroots(list(coef),maxsteps=1000,extraprec=100)
        assert all(abs(matrix(k,size)/ref)<mp.mpf('1e-55') for k in roots if not mp.im(k))
        print(size,mp.nstr(roots,18))

for cfg in ((.4,3.,0,-10.),(.4,2.,-2,-30.),(.4,2.,-2,-5.),(.5,2.,0,-10.),(.9,3.,0,-10.)):
    validate(*cfg)
