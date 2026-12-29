import numpy as np
from fractions import Fraction as Q
dx=17/16
e=np.finfo(float).eps.item()
w=(1+8*e)*2*dx
load=w/dx
rho=load*0.75-load*0.125-load*0.125
for x in [w,load,rho,dx*rho]: print(float(x).hex(),float(x))
print("rounded",dx*rho-dx*rho,"exact",float(Q(dx*rho)-Q(dx)*Q(rho)), "tolerance",1e-20*(1+dx*rho))
N=9
dx=1/32
k=np.fft.fftfreq(N,dx)*2*np.pi
r=np.zeros(N); r[[1,2]]=[-1,1]
fft=np.fft.fft
ifft=np.fft.ifft
j=np.real(ifft(1j*fft(r)/np.where(k!=0,k,1)))
i0=0
for speed in (36,18,9,4.5,2.25):
 for amp in range(1000,200000,128):
    raw=np.zeros(N)+speed
    raw[[1,2]]+=amp*dx*e/2
    J=float(sum(map(Q,raw))/N)+j*amp*e
    residual=max(abs(amp*r+np.real(ifft(1j*k*fft((J-J[0])/e)))))
    baseline=max(abs(amp*r+np.real(ifft(1j*k*fft(J/e)))))
    if residual<160 and baseline>300 and 1<np.ptp(J)/e:
        print("speed amp",speed,amp, "J",(J-speed)/e,"centering",residual,"baseline",baseline)
        i0+=1
        if i0%3==0: break
