"""Exercise FFTW's complex packing independently for a longitudinal pair."""
import ctypes as C, os, sys, math
from pathlib import Path
root=Path.home()/'.julia/artifacts'
libs=[p/'bin' for p in root.iterdir() if (p/'bin/libfftw3f-3.dll').is_file()]
for lib in libs:
    for small in (True,False):
        path=lib/('libfftw3f-3.dll' if small else 'libfftw3-3.dll')
        with os.add_dll_directory(str(lib)):
            fft=C.CDLL(str(path))
        prefix='fftwf_' if small else 'fftw_'
        plan=getattr(fft,prefix+'plan_dft_1d')
        plan.restype=C.c_void_p
        plan.argtypes=[C.c_int,C.c_void_p,C.c_void_p,C.c_int,C.c_uint]
        execute=getattr(fft,prefix+'execute')
        execute.argtypes=[C.c_void_p]
        destroy=getattr(fft,prefix+'destroy_plan')
        destroy.argtypes=[C.c_void_p]
        T=C.c_float if small else C.c_double
        n=3
        x=(T*6)()
        fwd,back=(plan(n,x,x,s,64) for s in (-1,1))
        try:
            for ratio in (1,2**(28 if small else 57)):
                nominal=[1,-.5,-.5]
                x[:]=[1,0,-.5,ratio,-.5,-ratio]
                execute(fwd)
                amps=list(x)
                # E and B represent equal x-directed spatial patterns in quadrature,
                # with variation along y. At h=2^-96 (f32) or h=2^-176 (f64),
                # s=1 exactly and the rotation couples x into z only.
                execute(back)
                check=[x[i]/n for i in range(0,6,2)]
                print(lib.parent.name,T,ratio,amps,check,max(abs(u-v) for u,v in zip(check,nominal)))
        finally:
            destroy(fwd);destroy(back)
