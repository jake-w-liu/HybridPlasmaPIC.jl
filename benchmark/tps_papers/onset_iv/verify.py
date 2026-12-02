#!/usr/bin/env python3
"""Refit the raw complex fields and compare with held-out plot amplitudes and fit records."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

CASES = {
    "fast744_history": "7da562e44f15c6011abb215117ad7824e92d9d051c90c09f1e329bc838c5db95",
    "fast744_reset": "8a630fa053dd0d4e6cd6294e6a7f442d7c721f7b9bebc02874bfc02b1cd152c6",
    "fast746_history": "791500f4e495388d80115a7e0c924e9cbf8e93d7f9e97ff60c5424bcf47086fb",
    "fast746_reset": "8adbc98c6841b04aa7304d31cadb14bf406dc51af2bfd7965c283aaaa40839a6",
}
TRACE_SHA = "9de336b1292cbeb5132494404d71a4a76204057547ddbfe740269425aa4ec09a"
WINDOWS = ((0.45, 0.85), (0.5, 0.8))
FIELDS = ("K dt end_time seed_density padding beam_dv beam_recurrence beam_response_mass "
          "sampled_equation_defect lower upper omega_real growth logamp_rms phase_rms "
          "growth_half_window_difference omega_half_window_difference").split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked_bytes(path, expected):
    blob = path.read_bytes()
    require(hashlib.sha256(blob).hexdigest() == expected, f"archive identity: {path}")
    return blob


def fit_rows(outputs):
    with (outputs / "fits.csv").open() as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == ["case", *FIELDS], "invalid fit columns")
        rows = {}
        for row in reader:
            require(None not in row and row["case"] in CASES, "invalid case/column in fits.csv")
            v = {k: float(row[k]) for k in FIELDS}
            key = (row["case"], (v["lower"], v["upper"]))
            require(all(np.isfinite(list(v.values()))) and key not in rows, f"invalid or duplicate fit: {key}")
            rows[key] = v
    require(set(rows) == {(s, w) for s in CASES for w in WINDOWS}, "incomplete fit inventory")
    return rows


def linefit(t, y):
    x = t - np.mean(t)
    slope = np.dot(x, y - np.mean(y)) / np.dot(x, x)
    return slope, np.sqrt(np.mean((y - np.mean(y) - slope * x) ** 2))


def measure(outputs, name, rows):
    """Recover both complex-field fits without reading a pole, archived fit or plot."""
    time = np.arange(40001, dtype=float)
    with (outputs / f"{name}.csv").open() as stream:
        require(stream.readline().strip() == "time,field_re,field_im,filtered_re,filtered_im", f"{name}: invalid columns")
        data = np.loadtxt(stream, delimiter=",")
    require(data.shape == (time.size, 5) and np.isfinite(data).all()
            and np.array_equal(time, data[:, 0]), f"{name}: missing, out-of-order or nonfinite samples")
    raw = data[:, 1] + 1j * data[:, 2]
    filt = data[:, 3] + 1j * data[:, 4]
    require(raw[0] == 0, f"{name}: initial perturbation is not charge neutral")
    independent = sosfiltfilt(butter(4, 0.03 / np.pi, output="sos"), raw)
    scale = np.max(np.abs(independent))
    require(scale > 0, f"{name}: zero field")
    discrepancy = np.max(np.abs(independent - filt)) / scale
    require(discrepancy < 2e-10, f"{name}: waveform is not the filtered raw field: {discrepancy}")
    refits = []
    for lower, upper in WINDOWS:
        v = rows[name, (lower, upper)]
        require(v['K'] == 0.14 and v['end_time'] == 40000 and v['seed_density'] == 1e-12,
                f"{name}: changed benchmark normalization")
        dt = v['dt']
        require(0 < dt <= 1 and np.isclose(round(1/dt)*dt, 1, rtol=2e-15, atol=0)
                and v['padding'].is_integer() and v['padding'] >= 2, f"{name}: invalid temporal or velocity grid")
        nfft = 1 << ((round(40000/dt) + 1)*int(v['padding']) - 1).bit_length()
        require(np.isclose(v['beam_recurrence'], nfft*dt, rtol=2e-15, atol=0)
                and np.isclose(v['beam_dv'], 2*np.pi/(0.14*dt*nfft), rtol=2e-15, atol=0)
                and v['beam_response_mass'] > 0 and 0 <= v['sampled_equation_defect'] < 2e-9,
                f"{name}: invalid response grid or defect")
        mask = (time > lower*time[-1]) & (time < upper*time[-1])
        ts, z = time[mask], independent[mask]
        require(np.all(np.abs(z) > 0), f"{name}: zero field in fit window")
        amp, phase = np.log(np.abs(z)), np.unwrap(np.angle(z))
        mid = len(z)//2

        def slope_delta(y):
            return abs(linefit(ts[:mid], y[:mid])[0] - linefit(ts[mid:], y[mid:])[0])

        g, a_rms = linefit(ts, amp)
        minus_omega, p_rms = linefit(ts, phase)
        actual = [g, -minus_omega, a_rms, p_rms, slope_delta(amp), slope_delta(phase)]
        supplied = [v[k] for k in ("growth", "omega_real", "logamp_rms", "phase_rms",
                                   "growth_half_window_difference", "omega_half_window_difference")]
        require(np.allclose(actual, supplied, rtol=1e-8, atol=2e-12), f"{name}: fit not recovered on {lower,upper}")
        require(a_rms < 0.01 and p_rms < 0.02, f"{name}: unresolved field fit on {lower,upper}")
        refits.append(dict(window=[lower, upper], growth=g, omega=-minus_omega,
                           logamp_rms=a_rms, phase_rms=p_rms))
    return time, raw, filt, discrepancy, refits


def verify(outputs, compact):
    rows = fit_rows(outputs)
    report = {}
    with np.load(io.BytesIO(checked_bytes(compact / "figure_initial_value.npz", TRACE_SHA)), allow_pickle=False) as archived:
        for name, digest in CASES.items():
            ref = json.loads(checked_bytes(compact / f"{name}_reference.json", digest))
            time, _, filt, discrepancy, refits = measure(outputs, name, rows)
            plotted = (time >= 1000) & (time <= 36000)
            reference_trace = archived[name + "_field"]
            require(np.array_equal(archived['t'], time[plotted]) and reference_trace.shape == archived['t'].shape,
                    f"{name}: archived plot grid")
            delta = np.abs(filt[plotted]) - reference_trace
            l2 = np.linalg.norm(delta) / np.linalg.norm(reference_trace)
            linf = np.max(np.abs(delta)) / np.max(reference_trace)
            require(l2 < 0.005 and linf < 0.01, f"{name}: plotted trace differs: L2={l2}, max={linf}")
            for w, fit in zip(WINDOWS, refits):
                v = rows[name, w]
                require(v['K'] == ref['K'] and v['end_time'] == ref['end']
                        and v['seed_density'] == ref['seed_fourier_density']
                        and abs(v['beam_response_mass'] - ref['beam_response_density']) < 2e-7,
                        f"{name}: archived normalization or beam mass differs")
                require(abs(fit['growth'] - ref['fitted_growth']) < 2e-7 and
                        abs(fit['omega'] - ref['fitted_omega_real']) < 2e-6,
                        f"{name}: fitted rate or frequency outside tolerance")
            v = rows[name, WINDOWS[0]]
            report[name] = dict(growth=v['growth'], archived_growth=ref['fitted_growth'],
                                signed_rate_error=v['growth']-ref['fitted_growth'], omega=v['omega_real'],
                                plot_relative_L2=float(l2), plot_peak_normalized_max=float(linf),
                                filter_relative_error=float(discrepancy), sampled_equation_defect=v['sampled_equation_defect'])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", type=Path)
    parser.add_argument("compact_inputs", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.outputs, args.compact_inputs), indent=2, allow_nan=False))
