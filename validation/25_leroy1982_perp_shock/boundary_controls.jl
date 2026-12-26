#!/usr/bin/env julia

# One change at a time on the unresolved Table 2 row and the largest Mach number
# of Figure 10. These diagnostics do not replace the two full runs of run.jl.
if !isdefined(@__MODULE__, :_leroy_history)
    include(joinpath(@__DIR__, "run.jl"))
end

# Integrate equation 7 directly from B, pe, uy and n without using the electric
# field or the SBP derivative. Here the inlet is on the right. Each difference
# of magnetic or electron pressure is divided by the mean density of the edge.
function _leroy_potential_terms(sh, V1, B2)
    (; Bz, pe, uy, n, x) = sh
    ramp = findlast(>((1 + B2) / 2), Bz)
    isnothing(ramp) && error("the magnetic ramp has left the box")
    magnetic = pressure = ions = 0.0
    largest = -Inf
    terms = (NaN, NaN, NaN)
    for i = length(x):-1:1
        if i < length(x)
            density = (n[i] + n[i+1]) / 2
            isfinite(density) && density > 0 || error("invalid density on edge $i")
            magnetic += (Bz[i]^2 - Bz[i+1]^2) / (2density)
            pressure += (pe[i] - pe[i+1]) / density
            ions -= (x[i+1] - x[i]) * (uy[i] * Bz[i] + uy[i+1] * Bz[i+1]) / 2
        end
        total = magnetic + pressure + ions
        isfinite(total) || error("nonfinite potential at node $i")
        if abs(x[i] - x[ramp]) <= 4 && total >= largest
            largest = total
            terms = (magnetic, pressure, ions)
        end
    end
    return (largest, terms...) .* (2 / V1^2)
end

function _leroy_boundary_history(; MA, eta_table, seed, samples, fixed_states)
    diagnostics = NTuple{8,Float64}[]
    function observe(sample, sh, B2)
        sample == samples[length(diagnostics)+1] || error("unexpected sample $sample")
        terms = _leroy_potential_terms(sh, MA, B2)
        push!(diagnostics, (terms..., sh.n[end], sh.pe[end], sh.Bz[end], sh.Bz[1]))
    end
    trajectory = _leroy_history(; MA, eta_table, seed, samples, fixed_states, observe)
    length(trajectory) == length(diagnostics) || error("missing boundary diagnostics")
    return [(row..., data...) for (row, data) in zip(trajectory, diagnostics)]
end

function leroy_boundary_controls(directory)
    names = (
        _LEROY_NAMES...,
        "potential_eq7",
        "magnetic",
        "pressure",
        "ion_drift",
        "inlet_n",
        "inlet_pe",
        "inlet_B",
        "outlet_B",
    )
    records = Tuple[]
    for (MA, eta_table, samples) in
        ((6.0, _LEROY_UNRESOLVED, _LEROY_SAMPLES), (10.0, 1e-4 * 10 / 6, _LEROY_MACH_SAMPLES))
        for fixed_states in (:none, :magnetic, :pressure, :both)
            histories = Vector{Vector{NTuple{length(names),Float64}}}(undef, 8)
            Threads.@threads for seed in eachindex(histories)
                histories[seed] =
                    _leroy_boundary_history(; MA, eta_table, seed, samples, fixed_states)
            end
            means = _leroy_average(histories, samples; columns = length(names))
            _write_csv(
                joinpath(directory, "MA$(Int(MA))_$fixed_states.csv"),
                ("seed", "time_Omega_ci", names...),
                (
                    (seed, t / 10, row...) for (seed, history) in enumerate(histories) for
                    (t, row) in zip(samples, history)
                ),
            )
            for (name, q) in zip(names, means)
                push!(records, (MA, eta_table, fixed_states, name, q.value, q.error, q.rms))
            end
            _write_csv(
                joinpath(directory, "summary.csv"),
                ("MA", "eta_table", "fixed_states", "quantity", "mean", "standard_error", "rms"),
                records,
            )
            println("M_A=$MA fixed_states=$fixed_states potential=$(means[2])")
            flush(stdout)
        end
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    options = _parse_single_artifact_args(
        ARGS;
        default_artifact_dir = joinpath(@__DIR__, "artifacts", "boundary_controls"),
    )
    leroy_boundary_controls(options.artifact_dir)
end
