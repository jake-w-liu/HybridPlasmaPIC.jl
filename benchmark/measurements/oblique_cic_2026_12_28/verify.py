"""Independent pressure-force check from deposited density only."""
from pathlib import Path
from itertools import product
from hashlib import sha256
import csv
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
POLICIES = ("pressure_gradient", "enthalpy_gradient")

def table(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))

def rms(values):
    return float(np.sqrt(np.mean(values**2)))

def pressure(n, d, policy):
    # First index x with physical ends, second y with a periodic seam.
    ky = np.fft.fftfreq(n.shape[1], d) * (2*np.pi)
    if n.shape[1] % 2 == 0:
        ky[len(ky)//2] = 0.0
    def dy(f):
        return np.fft.ifft(1j * ky * np.fft.fft(f, axis=1), axis=1).real
    def dx(f):
        return np.gradient(f, d, axis=0)
    assert np.all(n > 0) and policy in POLICIES
    h = 5/8 * (n**(2/3) - 1)
    if policy == "enthalpy_gradient":
        ex, ey = -dx(h), -dy(h)
    else:
        p = n**(5/3) / 4
        ex, ey = -dx(p) / n, -dy(p) / n
    rate = dy(ex) - dx(ey)
    # Integrate along each oriented edge using its two endpoints.
    rightward = d/2 * (ex[:-1] + ex[1:])
    upward = d/2 * (ey + np.roll(ey, -1, axis=1))
    def loop(xedge, yedge):
        return xedge - np.roll(xedge, -1, axis=1) + np.diff(yedge, axis=0)
    work = loop(rightward, upward)
    # A control integrating the gradient of the interpolated potential.
    potential_loop = loop(-np.diff(h, axis=0), h - np.roll(h, -1, axis=1))
    assert np.max(np.abs(potential_loop)) < 1e-13
    row_force = np.mean(n*ey, axis=1)
    mean_force = (row_force[1:-1].sum() + (row_force[0]+row_force[-1])/2) / (len(n)-1)
    return dict(grid_bz=rms(rate[4:-4]), work=rms(work[4:-4]),
                curl=rms(work[4:-4])/d**2, row_force=rms(row_force[4:-4]),
                mean_force=float(mean_force))

def verify(exports, measurements):
    archive = HERE.parent / "oblique_pressure_2026_12_28" / "independent.tsv"
    def key(r, field):
        return (float(r[field]), int(r["protons"]), int(r["seed"]))
    pins = {key(r, "dx"): r["sha256"] for r in table(archive)}
    rows = table(measurements)
    seen = {(*key(r, "cell"), r["policy"]):r for r in rows}
    assert len(rows) == len(seen) == 32
    maximum = 0.0
    print("dx protons policy grid_bz_rms loop_work_rms loop_curl_rms row_force_rms abs_mean_force")
    for d, p, policy in product((0.5, 0.25), (64, 20), POLICIES):
        values = []
        for seed in (1,2,3,4):
            row = seen[d,p,seed,policy]
            data = (exports/f"init{d}_{p}_{seed}.bin").read_bytes()
            assert sha256(data).hexdigest() == pins[d,p,seed]
            n = np.frombuffer(data, dtype="<f8").reshape(7, int(16/d), int(80/d)+1)[0,:].T
            assert sha256(n.T.tobytes()).hexdigest() == row["n_sha256"]
            metrics = pressure(n, d, policy)
            for name, x in metrics.items():
                err = abs(float(row[name])-x)
                assert err < 1e-12, (name, err)
                maximum = max(maximum, err)
            values.append([abs(x) for x in metrics.values()])
        print(d, p, policy, *(f"{x:.9g}" for x in np.mean(values, axis=0)))
    print(f"Matched {len(seen)*len(metrics)} measurements, max absolute difference {maximum:.3g}")

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    verify(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv)>2 else HERE/"gather.tsv")
