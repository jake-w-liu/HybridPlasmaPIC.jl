"""Opening and short-history edge compatibility on fixed Case 42/46 stencils."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
from scipy.fft import dst
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from verify import HERE, rms, table

UPSTREAM = HERE.parent / "oblique_upstream_2026_12_28"

def mixed(a, d):
    ky = np.fft.fftfreq(a.shape[1], d) * (2*np.pi)
    ky[len(ky)//2] = 0
    return np.gradient(a, d, axis=0), np.fft.ifft(1j * ky * np.fft.fft(a, axis=1), axis=1).real

def incidence_check(xedge, yedge, circulation):
    nx, ny = xedge.shape
    index = np.arange(nx*ny).reshape(nx,ny)
    vertical = nx*ny + np.arange(yedge.size).reshape(yedge.shape)
    col = np.stack((index, vertical[1:], np.roll(index, -1, axis=1), vertical[:-1]))
    signs = np.array((1,1,-1,-1))[:,None,None]
    c = coo_matrix((np.broadcast_to(signs, col.shape).ravel(),
                    (np.tile(index.ravel(), 4), col.ravel()))).tocsr()
    edges = np.concatenate([xedge.ravel(),yedge.ravel()])
    np.testing.assert_allclose(c@edges, circulation.ravel(), atol=1e-13, rtol=0)
    correction = c.T @ spsolve(c@c.T, c@edges)
    np.testing.assert_allclose(c@(edges - correction), 0, atol=1e-13, rtol=0)
    return correction @ correction

def diagnostic(fx, fy, d, check):
    xedge = 0.5*d*(fx[:-1]+fx[1:])
    yedge = 0.5*d*(fy+np.roll(fy,-1,axis=1))
    loop = xedge - np.roll(xedge,-1,axis=1) + np.diff(yedge,axis=0)
    nx, ny = loop.shape
    # C C^T is tridiagonal along x and periodic along y.
    eig = (4 - 2*np.cos(np.pi*np.arange(1,nx+1)/(nx+1))[:,None]
             - 2*np.cos(2*np.pi*np.arange(ny)/ny)[None,:])
    fourier = np.fft.fft(loop, axis=1, norm="ortho")
    coeff = dst(fourier.real, type=1, axis=0, norm="ortho")
    imag = dst(fourier.imag, type=1, axis=0, norm="ortho")
    smallest = ((coeff**2 + imag**2)/eig).sum()
    if check:
        np.testing.assert_allclose(smallest, incidence_check(xedge,yedge,loop), atol=1e-13, rtol=1e-12)
    energy = np.sum(xedge**2) + np.sum(yedge**2)
    assert 0 < smallest < energy
    return np.array([np.sum(loop**2), loop.size, smallest, energy])

def stats(values, d):
    ss, count, bound, energy = np.sum(values,axis=0)
    work = np.sqrt(ss/count)
    return f"{work:.8f} {work/d**2:.8f} {100*np.sqrt(bound/energy):.5f}"

def opening(exports):
    archive = HERE.parent / "oblique_pressure_2026_12_28" / "independent.tsv"
    print("opening dx ppc loop_work_rms per_area_rms minimum_edge_correction_pct")
    results = {}
    remaining = {(d,p,s) for d in (0.25,0.5) for p in (20,64) for s in (1,2,3,4)}
    for row in table(archive):
        d, p, seed = float(row["dx"]), int(row["protons"]), int(row["seed"])
        remaining.remove((d,p,seed))
        data = (exports/f"init{d}_{p}_{seed}.bin").read_bytes()
        assert sha256(data).hexdigest() == row["sha256"]
        n = np.frombuffer(data, dtype="<f8").reshape(7, int(16/d), int(80/d)+1)[0,:].T
        ex, ey = mixed(-5/8*(n**(2/3)-1),d)
        sample = diagnostic(ex[4:-4], ey[4:-4], d, seed==1)
        results.setdefault((d,p),[]).append(sample)
    assert not remaining
    for (d,p),values in results.items():
        print(d,p,stats(values,d))

def short(directory):
    print("seed dx zone channel loop_rms per_area_rms minimum_edge_correction_pct")
    remaining = {(s,d) for s in (1,7) for d in (0.25,0.5)}
    for row in table(UPSTREAM / "files.tsv"):
        name = row["file"]
        if not name.endswith("_r1_e0.0.bin"):
            continue
        d = float(name.split("_")[1][1:])
        seed = int(name.split("_")[0][1:])
        remaining.remove((seed,d))
        nx, ny = int(24/d)+1, int(4/d)
        raw = (directory/name).read_bytes()
        assert sha256(raw).hexdigest() == row["sha256"], name
        data = np.frombuffer(raw, dtype="<f8").reshape(25,nx*(4*ny+3))
        result = {}
        for t in range(16,25):
            bx,by,bz,n = data[t,:4*ny*nx].reshape(4,ny,nx).transpose(0,2,1)
            profile = np.sqrt(bx**2+by**2+bz**2).mean(axis=1)
            np.testing.assert_allclose(profile,data[t,4*ny*nx:4*ny*nx+nx],atol=1e-13,rtol=0)
            x = d*np.arange(nx)
            mid = (1+profile[x>5].max())/2
            j = np.nonzero(profile>=mid)[0][-1]
            front = x[j] + d*(profile[j]-mid)/(profile[j]-profile[j+1])
            ex,ey = mixed(-5/8*(n**(2/3)-1),d)
            assert rms(mixed(ey,d)[0]-mixed(ex,d)[1]) < 1e-12
            assert rms(mixed(bx,d)[0]+mixed(by,d)[1]) < 1e-11
            for zone,l,r in (("ramp",-3,3),("upstream",3,11)):
                start = np.searchsorted(x,front+l)
                stop = start + int((r-l)/d)
                assert 0 < start < stop < nx-1
                span = slice(start,stop+1)
                for channel,a,b in (("pressure",ex,ey),("magnetic",-by+np.sin(np.deg2rad(65)),bx-np.cos(np.deg2rad(65)))):
                    sample = diagnostic(a[span], b[span],d,True)
                    result.setdefault((zone,channel),[]).append(sample)
        for (zone,channel),values in result.items():
            print(seed,d,zone,channel,stats(values,d),flush=True)

    assert not remaining

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    if len(sys.argv) not in (2,3):
        raise ValueError("Supply opening exports and optionally the short histories")
    opening(Path(sys.argv[1]))
    if len(sys.argv)==3:
        short(Path(sys.argv[2]))
