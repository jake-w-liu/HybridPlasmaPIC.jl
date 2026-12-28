"""Full-time diagnostics in a narrow box. No scoring changes or parameter fits."""

from pathlib import Path
import sys
import csv
import numpy as np
from stress import read, check, rms, front, pressures, summary, WD, ARCHIVE

path = next(Path(sys.argv[1]).glob("*full.fields"))
h, x, B, n, u, J, E, pe, profiles = read(path)
nr, ny, nx = n.shape
raw = np.fromfile(path.with_suffix(".mom"), "<f8").reshape(nr, 2, 10, ny, nx)
assert (nr, ny, nx) == (161, 8, 161)
check(raw[:, 0, 0] + 2 * raw[:, 1, 0], n, 1.0e-11)
check(raw[:, 0, 1:4] + 2 * raw[:, 1, 1:4], n[:, None] * u, 1.0e-11)
check(raw[:, :, 0].mean(axis=2), profiles[:, 1:], 1.0e-11)
summary(path)
idx = np.arange(80, 161, 10)
xp = np.array([front(x, profiles[i, 0]) for i in idx])
tt = idx * 0.25
speed = np.dot(tt - tt.mean(), xp) / np.dot(tt - tt.mean(), tt - tt.mean())
delta = np.arange(-15.0, 5.01, 0.5)


def align(v, coords=x):
    assert min(xp) + min(delta) > min(coords) and max(xp) + max(delta) < max(coords)
    return np.mean(
        [np.interp(z + delta, coords, v[i]) for z, i in zip(xp, idx)], axis=0
    )


ref = {}
for row in csv.DictReader(
    (ARCHIVE / "oblique_pressure_2026_12_28" / "profiles42_enthalpy.tsv").open(),
    delimiter="\t",
):
    if row["run"] == "published_base":
        ref.setdefault(row["quantity"], []).append(float(row["mean"]))
m = align(profiles[:, 0])
print("front speed, peak", speed, m.max())
for i, q in enumerate(("B", "protons", "helium")):
    v = align(profiles[:, i])
    b = np.asarray(ref[q])
    scale = max(b) if i == 2 else b[:11].mean() - b[-5:].mean()
    print("width4", q, "error", rms(v - b) / scale)
cp, qp = pressures(B)
mid = (x[1:] + x[:-1]) / 2
c = align(cp[:, 0], mid)
q = align(qp[:, 0], mid)
p = raw[:, 0]
bt = B / np.linalg.norm(B, axis=1, keepdims=True)
vx = p[:, 1:4] / p[:, 0, None]
tensor = p[:, [4, 5, 6, 5, 7, 8, 6, 8, 9]].reshape(nr, 3, 3, ny, nx)
central = tensor - vx[:, :, None] * p[:, None, 1:4]
Ppara = np.einsum("tijyx,tiyx,tjyx->tyx", central, bt, bt)
Pperp = (np.einsum("tiiyx->tyx", central) - Ppara) / 2
assert np.min(Ppara) > 0 and np.min(Pperp) > 0
vth = align(((Ppara + 2 * Pperp) / (3 * p[:, 0])).mean(axis=1))
anis = align((Pperp / Ppara).mean(axis=1))
mean_field = align(np.linalg.norm(B.mean(axis=2), axis=1))
gap = m - mean_field
bg = np.array([np.cos(np.deg2rad(65)), np.sin(np.deg2rad(65)), 0.0])
var = align(np.sum((B - B.mean(axis=2, keepdims=True)) ** 2, axis=1).mean(axis=1))
ions = raw[:, 0] + 4 * raw[:, 1]
flow = align((ions[:, 4] - 2 * speed * ions[:, 1] + speed**2 * ions[:, 0]).mean(axis=1))
mass = align((ions[:, 1] - speed * ions[:, 0]).mean(axis=1))
pre = align(pe.mean(axis=1))
# Estimate normal momentum flux for profiles of ion second moments, electron
# pressure and magnetic stress. This is an illustration at a mean front speed.
# Corrugation and unsteady storage are included neither in a fit nor in a gate.
out = WD / "narrow.tsv"
with out.open("w", newline="") as stream:
    w = csv.writer(stream, delimiter="\t", lineterminator="\n")
    w.writerow(
        (
            "x",
            "Bref",
            "B",
            "norm_mean",
            "gap",
            "vector_variance",
            "effective_sigma_p",
            "Tperp_over_Tparallel",
            "Ppair",
            "Pcenter",
            "electron_p",
            "ion_xx",
            "mass_x",
            "Pi_pair",
            "Pi_center",
        )
    )
    for vals in zip(
        delta,
        ref["B"],
        m,
        mean_field,
        gap,
        var,
        np.sqrt(vth),
        anis,
        c,
        q,
        pre,
        flow,
        mass,
        flow + pre + c,
        flow + pre + q,
    ):
        w.writerow(vals)
for title, sel in (
    ("far", delta <= -10),
    ("behind", delta <= -3),
    ("trough", delta == -6),
    ("peak", delta == -1),
    ("ramp", abs(delta) < 3),
    ("ahead", delta >= 3),
):
    nums = (
        np.asarray(ref["B"]),
        m,
        mean_field,
        gap,
        np.sqrt(var),
        np.sqrt(vth),
        anis,
        c,
        q,
        flow + pre + c,
        flow + pre + q,
        mass,
    )
    print(
        title,
        "B_ref,M,mean,gap,rmsdelta,sigma,anis,Ppair,Pcenter,Pi_pair,Pi_center,mass",
        " ".join("%.6f" % a[sel].mean() for a in nums),
    )

# Exact identity in the reduced model. The reference supplies only |B|, so
# b*b/2-Bn*Bn here is a scalar benchmark and not the actual HYPSI stress.
b = np.asarray(ref["B"])
g = np.cos(np.deg2rad(65))
check(B[:, 0].mean(axis=1), g, 1.0e-10)
nodal = align((0.5 * np.sum(B * B, axis=1) - B[:, 0] ** 2).mean(axis=1))
var_x = align(((B[:, 0] - g) ** 2).mean(axis=1))
var_m = align(np.sum(B * B, axis=1).mean(axis=1)) - m * m
assert np.min(var_m) >= -1.0e-13
check(nodal, 0.5 * (m * m + var_m) - g * g - var_x)
components = {
    "paired_vs_scalar_reference": c + g * g - 0.5 * b * b,
    "pair_product": q - c,
    "center_to_node": nodal - q,
    "normal_variance": var_x,
    "magnitude_variance": -0.5 * var_m,
}
components = {k: 2 * v / (m + b) for k, v in components.items()}
check(sum(components.values()), m - b)
with (WD / "split.tsv").open("w", newline="") as stream:
    w = csv.writer(stream, delimiter="\t", lineterminator="\n")
    w.writerow(("x", "M_minus_b", *components.keys()))
    w.writerows(zip(delta, m - b, *components.values()))
for sel in (np.ones(41, dtype=bool), delta <= -3, abs(delta) < 3, delta >= 3):
    z = (m - b) * sel
    unit = b[:11].mean() - b[-5:].mean()
    print(
        "decomposition",
        min(delta[sel]),
        max(delta[sel]),
        "RMS contributions and signed squared-mismatch fractions",
    )
    for k, v in components.items():
        print(k, rms(sel * v) / unit, (v @ z) / (z @ z))
# Independent local stress discrepancy via the SBP first-difference square
# without multiplying the adjoining node values.
dB = np.diff(B, axis=-1)
variance = align(
    ((np.sum(dB * dB, axis=1) - 2 * dB[:, 0] ** 2) / 4.0).mean(axis=1), mid
)
check(variance, q - c)
# Compare global energy changes from independent endpoint tensors and moments with
# the exact cumulative production ledgers. Delta magnetic includes all RK steps.
records = np.loadtxt(path.with_suffix(".txt"))


def integral(value):
    line = value.sum(axis=1)
    return h * h * (line.sum(axis=1) - 0.5 * (line[:, 0] + line[:, -1]))


def change(a):
    return a - a[0]


ki = 0.5 * integral(ions[:, 4] + ions[:, 7] + ions[:, 9])
mag = 0.5 * integral(np.sum(B * B, axis=1))
elec = integral(pe) / (5.0 / 3.0 - 1.0)
assert records.shape == (161, 13)
# Addition done in binary64 with outputs over hundreds to thousands of energy units.
err1 = check(change(ki) - records[:, 6], records[:, 5], 5.0e-9)
err2 = check(change(mag), records[:, 10], 5.0e-9)
err3 = check(
    change(ki + mag + elec) - records[:, 6] + records[:, 7] + records[:, 11],
    records[:, 12],
    5.0e-9,
)
print("energy max errors, kinetic, magnetic, residual", err1, err2, err3)
net = records[:, 12] - records[:, 9]
electrical = records[:, 5] - records[:, 8]
electron = change(elec) + records[:, 11]
maxwell = records[:, 10] + records[:, 7] + records[:, 8] - records[:, 9]
check(electrical + electron + maxwell, net, 5.0e-9)
for i, j in ((0, 24), (24, 80), (80, 160), (0, 160)):
    xfers = [records[:, 6], electrical, electron, maxwell, net]
    vals = [a[j] - a[i] for a in xfers]
    print(
        tt[0] if i == 80 else i * 0.25,
        j * 0.25,
        "energy event, kick-current, electron, magnetic, net, percent",
        *vals,
        100 * vals[-1] / vals[0]
    )
# At frozen times hold the actual front fixed and remove one orthogonal set
# of modes at a time. No field correction enters the solver or gate.
N = nx - 1
angles = np.arange(nx)
D = np.cos(np.pi * np.outer(angles, angles) / N)
wt = np.ones(nx)
wt[[0, -1]] = 0.5
C = ((B * wt) @ D) * wt * 2 / N
check(C @ D, B, 2e-12)
C[..., angles > N // 2] = 0
low = C @ D
# A reflected full FFT gives the same truncated signal.
ext = np.concatenate([B, B[..., -2:0:-1]], axis=-1)
coef = np.fft.rfft(ext, axis=-1)
coef[..., N // 2 + 1 :] = 0.0
check(np.fft.irfft(coef, axis=-1)[..., :nx], low, 2e-12)


def observe(field):
    return align(np.linalg.norm(field, axis=1).mean(axis=1))


unit = b[:11].mean() - b[-5:].mean()
frozen = {
    "all": m,
    "smooth": observe(low),
    "mean_y": mean_field,
    "both": observe(low.mean(axis=2, keepdims=True)),
}
with (WD / "frozen.tsv").open("w", newline="") as stream:
    w = csv.writer(stream, delimiter="\t", lineterminator="\n")
    w.writerow(("x", "published", *frozen.keys()))
    w.writerows(zip(delta, b, *frozen.values()))
for label, v in frozen.items():
    print(
        "frozen",
        label,
        "peak, rms gap, rms change, trough, ramp, ahead",
        np.max(v),
        rms(v - b) / unit,
        rms(v - m) / unit,
        v[18],
        v[28],
        v[-5:].mean(),
    )
for label, field in (("all", B), ("smooth", low), ("upper", B - low)):
    vn = align(((np.linalg.norm(field, axis=1)) ** 2).mean(axis=1))
    print(
        label,
        "rms amplitude in downstream, ramp, upstream",
        *(np.sqrt(vn[a].mean()) for a in (delta <= -3, abs(delta) < 3, delta >= 3))
    )
