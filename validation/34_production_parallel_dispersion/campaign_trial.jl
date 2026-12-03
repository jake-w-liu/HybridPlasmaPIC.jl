#!/usr/bin/env julia

using TOML

if !isempty(ARGS) && ARGS[1] == "observe"
    include(joinpath(@__DIR__, "..", "common.jl"))
    include(joinpath(@__DIR__, "..", "parallel_wave_history.jl"))
end

function _campaign_real(record, key)
    value = record[key]
    value isa Real && !(value isa Bool) || throw(ArgumentError("campaign $key must be real"))
    stored = Float64(value)
    isfinite(stored) || throw(ArgumentError("campaign $key must be finite"))
    return stored
end

function _campaign_integer(record, key, lower)
    value = record[key]
    value isa Int && lower <= value < typemax(Int) ||
        throw(ArgumentError("campaign $key must be an integer of at least $lower"))
    return value
end

function _campaign_wave_problem(path)
    input = TOML.parsefile(path)
    branch = input["branch"]
    branch in ("whistler", "ioncyclotron") || throw(ArgumentError("unknown cold-wave branch"))
    mode = _campaign_integer(input, "mode", 1)
    intervals = _campaign_integer(input, "intervals", 1)
    cadence = _campaign_real(input, "sample_interval")
    amplitude = _campaign_real(input, "amplitude")
    uncertainty = _campaign_real(input, "reference_uncertainty")
    duration = intervals * cadence
    cadence > 0 && isfinite(duration) && 0 < amplitude <= 1e-2 && uncertainty >= 0 ||
        throw(ArgumentError("invalid cold-wave cadence, amplitude or reference uncertainty"))
    return (; branch = Symbol(branch), mode, intervals, cadence, amplitude, uncertainty, duration)
end

function _campaign_cold_reference(folder, problem)
    # For k=mode in the 2π box with η=0, the signed imaginary rates are
    # the roots of ω²-k²ω-k². Use the rationalized lower root.
    k = BigFloat(problem.mode)
    root = sqrt(k^2 + 4)
    rate = problem.branch === :whistler ? k * (k + root) / 2 : -2k / (k + root)
    return open(joinpath(folder, "reference.csv"), "w") do io
        println(io, "sample,weight,B_real,B_real_uncertainty,B_imag,B_imag_uncertainty")
        for index = 0:problem.intervals
            angle = rate * BigFloat(index * problem.cadence)
            sine, cosine = sincos(angle)
            b_real, b_imag = Float64(problem.amplitude * cosine), Float64(problem.amplitude * sine)
            # The actual endpoint sample weights follow the trapezoidal rule.
            weight = index in (0, problem.intervals) ? 0.5 : 1
            println(
                io,
                join(
                    (
                        "time$index",
                        weight,
                        b_real,
                        problem.uncertainty,
                        b_imag,
                        problem.uncertainty,
                    ),
                    ',',
                ),
            )
        end
    end
end

function _campaign_observation(folder, problem, path)
    input = TOML.parsefile(path)
    solver = input["solver"]
    solver in ("hall", "hybrid") || throw(ArgumentError("unknown cold-wave solver"))
    solver = Symbol(solver)
    n = _campaign_integer(input, "cells", 8)
    nppc = _campaign_integer(input, "particles_per_cell", 1)
    subcycles = _campaign_integer(input, "subcycles", 1)
    dt = _campaign_real(input, "dt")
    steps = _parallel_wave_steps(
        solver,
        problem.mode,
        n,
        dt,
        problem.duration,
        nppc,
        0.0,
        problem.amplitude,
        subcycles,
    )
    stride, remainder = divrem(steps, problem.intervals)
    stride > 0 && iszero(remainder) && stride * dt == problem.cadence || throw(
        ArgumentError("the run must reach every frozen sample directly with an integer step count"),
    )
    setup = @timed _parallel_wave_state(
        solver,
        problem.branch,
        problem.mode,
        n,
        nppc,
        0.0,
        problem.amplitude;
        continuum_seed = true,
    )
    state, particles = setup.value
    evolution = @timed _sample_parallel_wave!(
        state,
        particles,
        problem.mode,
        dt,
        steps,
        subcycles;
        sample_every = stride,
    )
    history = evolution.value
    all(i -> history.times[i] == (i - 1) * problem.cadence, eachindex(history.times)) ||
        throw(ArgumentError("represented solver clock does not match the frozen sample times"))
    all(isfinite, history.samples) && isfinite(history.density_error) ||
        throw(ArgumentError("nonfinite cold-wave observation"))
    open(joinpath(folder, "observations.csv"), "w") do io
        println(io, "sample,B_real,B_imag")
        for (i, sample) in enumerate(history.samples)
            println(io, "time$(i - 1),$(real(sample)),$(imag(sample))")
        end
    end
    0 <= setup.compile_time <= setup.time && 0 <= evolution.compile_time <= evolution.time ||
        throw(ArgumentError("reported runtime compilation overlaps the timed segments"))
    ns(seconds) = floor(Int, 1e9 * seconds)
    measurement = Dict(
        "compile_ns" => ns(setup.compile_time + evolution.compile_time),
        "setup_ns" => ns(setup.time - setup.compile_time),
        "steady_ns" => ns(evolution.time - evolution.compile_time),
        "host_peak_bytes" => Int(Sys.maxrss()),
    )
    open(joinpath(folder, "measurement.toml"), "w") do io
        TOML.print(io, measurement; sorted = true)
    end
    @info "Collected cold-wave observations" solver steps samples = length(history.samples) density_error =
        history.density_error
    return nothing
end

function _campaign_trial(args)
    if length(args) == 3 && args[1] == "reference"
        problem = _campaign_wave_problem(args[2])
        return _campaign_cold_reference(mkdir(args[3]), problem)
    elseif length(args) == 4 && args[1] == "observe"
        problem = _campaign_wave_problem(args[2])
        return _campaign_observation(mkdir(args[4]), problem, args[3])
    end
    throw(ArgumentError("expected reference PROBLEM NEW_DIR or observe PROBLEM CONFIG NEW_DIR"))
end

if abspath(PROGRAM_FILE) == @__FILE__
    _campaign_trial(ARGS)
end
