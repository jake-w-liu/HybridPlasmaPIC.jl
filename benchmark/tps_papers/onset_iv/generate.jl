#!/usr/bin/env julia
# Run the field evolution before looking at any dispersion poles or archived traces.
using HybridPlasmaPIC: TPSLinearIV as IV, TPSOnset
include(joinpath(@__DIR__, "..", "onset", "load_inputs.jl"))
include(joinpath(@__DIR__, "measure.jl"))

const CASES = ("fast744_history", "fast744_reset", "fast746_history", "fast746_reset")

function generate_iv(
    inputs::String,
    destination::String;
    dt::Float64 = 0.1,
    padding::Int = 4,
    prepared::Bool = false,
)
    inputs = realpath(inputs)
    destination = joinpath(realpath(dirname(abspath(destination))), basename(abspath(destination)))
    parts = splitpath(relpath(destination, inputs))
    first(parts) == ".." || throw(ArgumentError("output must be outside the compact input tree"))
    (ispath(destination) || islink(destination)) &&
        throw(ArgumentError("output already exists: $destination"))
    # The archived measurement uses a 1/ωpe output interval and a 40000/ωpe record.
    K, duration, amplitude, cutoff = 0.14, 40000, 1e-12, 0.03
    isfinite(dt) && 0 < dt <= 1 && padding >= 2 ||
        throw(ArgumentError("require 0 < dt ≤ 1 and padding ≥ 2"))
    stride = round(Int, 1 / dt)
    isapprox(stride * dt, 1.0; rtol = 8eps(Float64)) ||
        throw(ArgumentError("dt must divide the unit output interval"))
    samples = Base.checked_add(Base.checked_mul(duration, stride), 1)
    data = if prepared
        python = get(ENV, "PYTHON", "python3")
        bridge = joinpath(@__DIR__, "prepared_inputs.py")
        reconstruct_onset_states(TOML.parse(read(`$python $bridge $inputs`, String)), 32)
    else
        load_onset_inputs(inputs)
    end
    support = TPSOnset.beam_support(data.beam)
    beam = IV.beam_characteristic(
        w -> TPSOnset.beam_marginal(data.beam, w),
        support,
        K,
        dt,
        samples;
        padding,
    )
    stage = mktempdir(dirname(destination))
    try
        if prepared
            open(joinpath(stage, "primary.toml"), "w") do io
                TOML.print(io, Dict("input_sha256" => data.input_sha256); sorted = true)
            end
        end
        open(joinpath(stage, "fits.csv"), "w") do fits
            println(
                fits,
                "case,K,dt,end_time,seed_density,padding,beam_dv,beam_recurrence,beam_response_mass,sampled_equation_defect,lower,upper,omega_real,growth,logamp_rms,phase_rms,growth_half_window_difference,omega_half_window_difference",
            )
            for id in CASES
                state = data.states[id]
                characteristic(mix) =
                    IV.gaussian_characteristic(mix.centers, mix.weights, mix.sigma, K, dt, samples)
                e = characteristic(state.electron)
                i = characteristic(state.ion)
                sol = IV.neutral_seed_field(
                    e,
                    i,
                    beam.response,
                    state.ne,
                    state.ni,
                    state.mass_ratio,
                    K,
                    dt;
                    amplitude,
                )
                sol.defect < 2e-9 ||
                    error("$id: relative Volterra defect $(sol.defect) exceeds 2e-9")
                field = sol.field[1:stride:end]
                measured_dt = stride * dt
                filtered = OnsetMeasurement.measure_lowpass(field, measured_dt, cutoff)
                # The common primary window and sensitivity window are chosen before fitting.
                for (lower, upper) in ((0.45, 0.85), (0.50, 0.80))
                    fit = OnsetMeasurement.fit_window(filtered, measured_dt, lower, upper)
                    println(
                        fits,
                        join(
                            (
                                id,
                                K,
                                dt,
                                (length(field) - 1) * measured_dt,
                                amplitude,
                                padding,
                                beam.dv,
                                beam.recurrence_time,
                                real(first(beam.response)),
                                sol.defect,
                                lower,
                                upper,
                                fit.omega,
                                fit.gamma,
                                fit.logamp_rms,
                                fit.phase_rms,
                                fit.gamma_window_difference,
                                fit.omega_window_difference,
                            ),
                            ',',
                        ),
                    )
                end
                open(joinpath(stage, "$id.csv"), "w") do io
                    println(io, "time,field_re,field_im,filtered_re,filtered_im")
                    for j in eachindex(field, filtered)
                        println(
                            io,
                            join(
                                (
                                    (j - 1) * measured_dt,
                                    real(field[j]),
                                    imag(field[j]),
                                    real(filtered[j]),
                                    imag(filtered[j]),
                                ),
                                ',',
                            ),
                        )
                    end
                end
            end
        end
        mv(stage, destination)
    finally
        isdir(stage) && rm(stage; recursive = true)
    end
    return destination
end

if abspath(PROGRAM_FILE) == @__FILE__
    prepared = !isempty(ARGS) && first(ARGS) == "--prepared"
    args = prepared ? ARGS[2:end] : ARGS
    2 <= length(args) <= 4 ||
        error("usage: generate.jl [--prepared] INPUT_DIR NEW_OUTPUT_DIR [DT=0.1] [PADDING=4]")
    generate_iv(
        args[1],
        args[2];
        prepared,
        dt = length(args) >= 3 ? parse(Float64, args[3]) : 0.1,
        padding = length(args) == 4 ? parse(Int, args[4]) : 4,
    )
end
