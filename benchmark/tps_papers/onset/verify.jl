#!/usr/bin/env julia
# Compare *already generated* data. This program does not solve for a pole.
using HybridPlasmaPIC: TPSOnset
using SHA: sha256
using TOML
include("load_inputs.jl")

function pole_table(text; archived = false)
    io = IOBuffer(text)
    header = "case,K,phase_real,phase_imag,omega_real,growth"
    archived || (header *= ",residual,dielectric_residual,iterations")
    readline(io) == header || error("bad pole table schema")
    rows = Dict{Tuple{String,Float64},Tuple{ComplexF64,Float64,Float64}}()
    for line in eachline(io)
        fields = split(line, ',')
        length(fields) == (archived ? 6 : 9) || error("malformed pole record")
        k, re, imz, omega, rate = parse.(Float64, fields[2:6])
        k > 0 && all(isfinite, (k, re, imz, omega, rate)) || error("invalid pole")
        # A small dielectric residual also certifies Langmuir roots, which are
        # not the tracked ion-acoustic branch in either table.
        TPSOnset.on_branch(complex(re, imz)) || error("pole outside the acoustic phase window")
        isapprox(k * re, omega; rtol = 1e-13) && isapprox(k * imz, rate; rtol = 1e-13) ||
            error("saved rate or frequency inconsistent with phase")
        if !archived
            residual, scaled = parse.(Float64, fields[7:8])
            0 <= residual <= 5e-13 &&
                0 <= scaled <= 1e-9 &&
                isapprox(residual / k^2, scaled; rtol = 1e-13) &&
                1 <= parse(Int, fields[9]) <= 30 || error("invalid convergence record")
        end
        key = (fields[1], k)
        haskey(rows, key) && error("duplicate pole $key")
        rows[key] = (complex(re, imz), omega, rate)
    end
    return rows
end

# Independent no-beam oracle, not the causal Fourier-transform quadrature in the
# solver. Integrate in complex velocity along Im(w)=-2σ, below every tracked z.
# Shifting down from Im(z)>0 continues *the same* pole across the real axis. The
# Gaussian contour tail beyond 12σ is < 2e-31 of peak and the integrand is smooth.
function contour(g)
    lo, hi = extrema(g.centers) .+ (-12g.sigma, 12g.sigma)
    n = ceil(Int, (hi - lo) / (g.sigma / 16))
    h = (hi - lo) / n
    w = [complex(lo + (j - 0.5) * h, -2g.sigma) for j = 1:n]
    p = [
        (h / (sqrt(2pi) * g.sigma)) * sum(
            g.weights[i] * exp(-0.5 * ((v - g.centers[i]) / g.sigma)^2) for
            i in eachindex(g.weights)
        ) for v in w
    ]
    return (; w, p)
end

function contour_value(c, z)
    imag(first(c.w)) < imag(z) || error("pole below validation contour")
    return sum(c.p[j] / (c.w[j] - z)^2 for j in eachindex(c.w))
end

# Independent of the pole solver's transform nodes. Integrate smooth panels of F
# and H to check density/current units, reflection sign, and relativistic weighting.
function beam_moments(b)
    f0 = f1 = h0 = 0.0
    edges = TPSOnset.beam_breakpoints(b)
    for (lo, hi) in zip(edges, @view edges[2:end])
        n = 256
        h = (hi - lo) / n
        for j = 0:n
            w = lo + j * h
            weight = (j == 0 || j == n ? 1 : isodd(j) ? 4 : 2) * h / 3
            f = TPSOnset.beam_marginal(b, w; response_weight = false)
            weighted = TPSOnset.beam_marginal(b, w)
            0 <= weighted <= f || error("invalid beam inertia or density at $w")
            f0 += weight * f
            f1 += weight * w * f
            h0 += weight * weighted
        end
    end
    return (; density = f0, current = f1, response_density = h0)
end

function verify_onset(inputs, output; python = get(ENV, "PYTHON", "python3"))
    primary = load_onset_inputs(inputs; python)
    metadata = TOML.parsefile(joinpath(output, "metadata.toml"))
    metadata["schema"] == "tps_onset_v1" && metadata["input_sha256"] == primary.input_sha256 ||
        error("input provenance or schema mismatch")
    for name in ("full_poles.csv", "no_beam_poles.csv", "refinement.csv")
        bytes2hex(open(sha256, joinpath(output, name))) == metadata["output_sha256"][name] ||
            error("generated table hash mismatch: $name")
    end
    full = pole_table(read(joinpath(output, "full_poles.csv"), String))
    control = pole_table(read(joinpath(output, "no_beam_poles.csv"), String))
    bridge = joinpath(@__DIR__, "read_spectrum.py")
    spectrum = joinpath(inputs, "dispersion", "spectrum.json")
    archive = pole_table(read(`$python $bridge $spectrum`, String); archived = true)
    grid = (2:136) ./ 400
    required = Set((name, k) for name in keys(primary.states) for k in grid)
    all(table -> Set(keys(table)) == required, (archive, full, control)) ||
        error("missing or unexpected state/wavenumber")

    max_phase = max_rate = max_frequency = 0.0
    max_control_residual = max_dielectric = 0.0
    max_charge_error = max_beam_current_error = 0.0
    beam = beam_moments(primary.beam)
    for (name, s) in primary.states
        e = contour(s.electron)
        i = contour(s.ion)
        max_charge_error = max(max_charge_error, abs(s.ne + beam.density - s.ni))
        max_beam_current_error =
            max(max_beam_current_error, abs(beam.current - primary.beam_current[name]))
        for k in grid
            key = (name, k)
            phase, omega, rate = full[key]
            phase0, omega0, rate0 = archive[key]
            max_phase = max(max_phase, abs(phase - phase0))
            max_frequency = max(max_frequency, abs(omega - omega0))
            max_rate = max(max_rate, abs(rate - rate0))
            z = control[key][1]
            raw =
                abs(s.ne * contour_value(e, z) + (s.ni / s.mass_ratio) * contour_value(i, z) - k^2)
            max_control_residual = max(max_control_residual, raw)
            max_dielectric = max(max_dielectric, raw / k^2)
        end
    end
    max_phase <= 2e-10 && max_rate <= 5e-11 && max_frequency <= 5e-11 || error(
        "full direct-beam poles disagree with published spectrum: $max_phase $max_rate $max_frequency",
    )
    max_control_residual <= 5e-11 && max_dielectric <= 1e-7 || error(
        "direct no-beam controls fail independent Gaussian contour: $max_control_residual $max_dielectric",
    )
    # Nref=200k, and the observer's causal drive uses a finite energy/pitch quadrature.
    max_charge_error <= 1e-5 && max_beam_current_error <= 3e-6 || error(
        "retarded reflected density/current disagree with observer: $max_charge_error $max_beam_current_error",
    )
    summary = Dict(
        "full_poles_checked" => length(full),
        "no_beam_poles_checked" => length(control),
        "full_max_abs_phase_error" => max_phase,
        "full_max_abs_frequency_error" => max_frequency,
        "full_max_abs_growth_error" => max_rate,
        "no_beam_max_abs_contour_residual" => max_control_residual,
        "no_beam_max_abs_contour_dielectric" => max_dielectric,
        "beam_number_density" => beam.density,
        "beam_response_density" => beam.response_density,
        "beam_particle_current" => beam.current,
        "max_snapshot_charge_error" => max_charge_error,
        "max_observer_current_error" => max_beam_current_error,
        "published_full_spectrum_sha256" => bytes2hex(open(sha256, spectrum)),
    )
    TOML.print(stdout, summary; sorted = true)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: verify.jl COMPACT_INPUTS GENERATED_OUTPUT_DIRECTORY")
    verify_onset(ARGS...)
end
