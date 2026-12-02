#!/usr/bin/env python3
"""Compare fresh real/imaginary field histories with the immutable plotted amplitudes and fits."""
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
WINDOWS = {(0.45, 0.85), (0.5, 0.8)}
FIELDS = ("K dt end_time seed_density padding beam_dv beam_recurrence beam_response_mass "
          "sampled_equation_defect lower upper omega_real growth logamp_rms phase_rms "
          "growth_half_window_difference omega_half_window_difference").split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked_bytes(path, expected):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, f"archive identity: {path}")
    return data


def linefit(t, y):
    x = t - np.mean(t)
    slope = np.dot(x, y - np.mean(y)) / np.dot(x, x)
    return slope, np.sqrt(np.mean((y - np.mean(y) - slope * x) ** 2))


def verify(outputs, compact):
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
    time = np.arange(40001, dtype=float)
    sos = butter(4, 0.03 / np.pi, output="sos")  # unit output interval, angular cutoff 0.03
    trace = checked_bytes(compact / "figure_initial_value.npz", TRACE_SHA)
    report = {}
    with np.load(io.BytesIO(trace), allow_pickle=False) as archived:
        plotted = (time >= 1000) & (time <= 36000)
        require(np.array_equal(archived["t"], time[plotted]), "archived plot grid")
        for name, digest in CASES.items():
            ref = json.loads(checked_bytes(compact / f"{name}_reference.json", digest))
            path = outputs / f"{name}.csv"
            with path.open() as stream:
                require(stream.readline().strip() == "time,field_re,field_im,filtered_re,filtered_im", f"{name}: invalid columns")
                data = np.loadtxt(stream, delimiter=",")
            require(data.shape == (time.size, 5) and np.isfinite(data).all()
                    and np.array_equal(time, data[:, 0]), f"{name}: missing, out-of-order or nonfinite samples")
            raw = data[:, 1] + 1j * data[:, 2]
            filt = data[:, 3] + 1j * data[:, 4]
            require(raw[0] == 0, f"{name}: initial perturbation is not charge neutral")
            independent = sosfiltfilt(sos, raw)
            filter_discrepancy = np.max(np.abs(independent - filt)) / np.max(np.abs(independent))
            require(filter_discrepancy < 2e-10, f"{name}: filtered waveform is not derived from the raw field: {filter_discrepancy}")
            reference_trace = archived[name + "_field"]
            delta = np.abs(filt[plotted]) - reference_trace
            l2 = np.linalg.norm(delta) / np.linalg.norm(reference_trace)
            linf = np.max(np.abs(delta)) / np.max(reference_trace)
            require(l2 < 0.005 and linf < 0.01, f"{name}: plotted trace differs: L2={l2}, max={linf}")
            for lower, upper in WINDOWS:
                v = rows[name, (lower, upper)]
                require(v['K'] == ref['K'] == 0.14 and v['end_time'] == ref['end'] == 40000
                        and v['seed_density'] == ref['seed_fourier_density'] == 1e-12,
                        f"{name}: changed benchmark normalization")
                dt = v['dt']
                require(0 < dt <= 1 and np.isclose(round(1/dt) * dt, 1, rtol=2e-15, atol=0)
                        and v['padding'].is_integer() and v['padding'] >= 2, f"{name}: invalid temporal or velocity grid")
                nfft = 1 << ((round(40000/dt) + 1) * int(v['padding']) - 1).bit_length()
                require(np.isclose(v['beam_recurrence'], nfft * dt, rtol=2e-15, atol=0)
                        and np.isclose(v['beam_dv'], 2*np.pi/(0.14*dt*nfft), rtol=2e-15, atol=0)
                        and abs(v['beam_response_mass'] - ref['beam_response_density']) < 2e-7
                        and 0 <= v['sampled_equation_defect'] < 2e-9, f"{name}: invalid response-grid/defect diagnostics")
                mask = (time > lower * time[-1]) & (time < upper * time[-1])
                ts, z = time[mask], independent[mask]
                amp, phase = np.log(np.abs(z)), np.unwrap(np.angle(z))
                middle = len(z) // 2
                def slope_delta(y):
                    return abs(linefit(ts[:middle], y[:middle])[0] - linefit(ts[middle:], y[middle:])[0])
                g, a_rms = linefit(ts, amp)
                minus_omega, p_rms = linefit(ts, phase)
                actual = [g, -minus_omega, a_rms, p_rms, slope_delta(amp), slope_delta(phase)]
                supplied = [v[k] for k in ("growth", "omega_real", "logamp_rms", "phase_rms", "growth_half_window_difference", "omega_half_window_difference")]
                require(np.allclose(actual, supplied, rtol=1e-8, atol=2e-12), f"{name}: fit not recovered from field on window {lower,upper}")
                require(a_rms < 0.01 and p_rms < 0.02 and abs(g - ref['fitted_growth']) < 2e-7
                        and abs(-minus_omega - ref['fitted_omega_real']) < 2e-6,
                        f"{name}: fitted rate, frequency, or residual outside tolerance")
            summary = rows[name, (0.45, 0.85)]
            report[name] = dict(growth=summary['growth'], archived_growth=ref['fitted_growth'],
                                signed_rate_error=summary['growth']-ref['fitted_growth'], omega=summary['omega_real'],
                                plot_relative_L2=float(l2), plot_peak_normalized_max=float(linf),
                                filter_relative_error=float(filter_discrepancy), sampled_equation_defect=summary['sampled_equation_defect'])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", type=Path)
    parser.add_argument("compact_inputs", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.outputs, args.compact_inputs), indent=2, allow_nan=False))
