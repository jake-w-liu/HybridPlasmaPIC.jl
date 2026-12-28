import math
from mpmath import mp
mp.dps=70
r,z,kr,kz=map(mp.mpf,(0.6141832528001021,-0.12196181766936787,1840.5198251822926,3985.7776473249323))
rho=mp.hypot(r-mp.mpf(.67),z)
s,e,mp0,eps0,om,R=map(mp.mpf,(.4,1.6022e-19,1.6726e-27,8.8542e-12,2*math.pi*80e6,.67))
k0=kr*mp.cos(2)-kz*mp.sin(2)
fac=mp.mpf(.5*7.9/2*1.6*(.67*(.22/.67))**2)/(mp.mpf(.22/.67)*R**2)**2
br=2*fac*r*z/mp.mpf(1.6)**2;bz=-fac*(r*r-R*R+2*z*z/mp.mpf(1.6)**2);bf=mp.mpf(7.9)*R/r;B=mp.sqrt(br*br+bz*bz+bf*bf)
S,D,P=1.,0.,1.
s=mp.sqrt(r*r*z*z/mp.mpf(1.6)**2+(r*r-R*R)**2/4)/(mp.mpf(.22/.67)*R**2)
for n,q,m in zip((1e20*(1-s*s)**3,5.2e19*(1-.7*s*s)**3,2.4e19*(1-.7*s*s)**3),(-1,1,2),(1/1836.,2.,3.)):
  wp=n*(q*e)**2/(m*mp0*eps0)
  oc=B*q*e/(m*mp0)
  S+=wp/(oc**2-om**2)
  D+=oc/om*wp/(oc**2-om**2)
  P-=wp/om**2
def polynomial(k):
 kphi=-5.
 u,v=k*mp.cos(2)+2/rho*mp.sin(2),-k*mp.sin(2)+2/rho*mp.cos(2)
 n=(2.9979e8/om)**2*(u**2+v**2+kphi**2)
 p=((2.9979e8/om)*(u*br+v*bz+kphi*bf)/B)**2
 t=n-p
 A=n-S; b=p-S
 det=-A*(S*t+P*b)-D*D*(t-P)
 return det/n**2
root=mp.findroot(polynomial,k0)
print('old',k0,'oracle',root,'diff',root-k0,'rel',abs((root-k0)/root))
for k in (k0-abs(k0)*2**-26,k0,k0+abs(k0)*2**-26): print('det/N^4',polynomial(k))
