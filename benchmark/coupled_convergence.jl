# julia --startup-file=no --project=. benchmark/coupled_convergence.jl plane_cic line_ngp
#
# With no names, run all seven step sweeps from validation case 50. Keep its
# reference, endpoint metric, fit and limits. Write one row per requested
# maximum step and one row per accepted interval to results/. The validation
# runner owns the gate. This diagnostic also checks a vacuum wave on the
# actual time grid against the complex transfer of the two-stage method.
module CoupledConvergence

include(joinpath(@__DIR__, "..", "validation", "50_coupled_error_control", "run.jl"))

# Only the diagnostic driver inspects several deeply nested schemas.
# Keep its compiler settings local. Applying them to the enclosing
# module also interprets the spline loops in the RK4 reference.
module Driver
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
using HybridPlasmaPIC, Statistics
using ..CoupledConvergence:
    _COUPLED_CASES,
    _COUPLED_LIMITS,
    _COUPLED_PROFILES,
    _COUPLED_SETTING,
    _continuous_motion,
    _coupled_fields,
    _coupled_model,
    _coupled_names,
    _coupled_state,
    _domain,
    _exponent,
    _periodic_plasma,
    _root_mean_square,
    _spline,
    _state_difference,
    _write_csv

function progress(name, stage, h = nothing)
    println((; name, stage, h))
    flush(stdout)
end

function accepted_grid(st, species, duration)
    diagnostics = electromagnetic_diagnostics(st, species)
    if st isa PlanarNGPEMPICStepper
        report = diagnostics.last_ngp_macro
        dt = Float64[row.duration for row in report.accepted]
        jumps = Int[length(row.crossings) for row in report.accepted]
        retries = length(report.rejected)
        elapsed = last(report.accepted).elapsed_after
        finish = report.source_finish
    else
        report = diagnostics.last_error_control_report
        dt = Float64[row.dt for row in report.intervals]
        jumps = zeros(Int, length(dt))
        retries = length(report.rejections)
        elapsed = report.elapsed_after
        finish = report.finish
    end
    # A zero-time NGP crossing changes ownership without a field step.
    all(i -> dt[i] > 0 || (iszero(dt[i]) && jumps[i] > 0), eachindex(dt)) ||
        error("invalid accepted interval")
    Q = Rational{BigInt}
    finish == Q(duration) && elapsed == sum(Q, dt) || error("accepted clocks differ")
    return (; dt, jumps, retries, clock_defect = Float64(elapsed - finish))
end

# Measure the part of the transverse field error at the largest retained |k|.
# The reference DFT is unnormalized. Parseval gives the same squared RMS as
# in physical space after division by N² and by the three vector components.
function endpoint_errors(plasma, difference)
    x, v, E, B = map(a -> sqrt(mean(abs2, a)), difference)
    (; k, inverse, transform) = plasma
    k2 = vec(sum(abs2, k; dims = 2))
    shell = findall(==(maximum(k2)), k2)
    function shell_power(field)
        modes = transform * field
        modes .-= k .* inverse .* sum(k .* modes; dims = 2)
        return sum(abs2, modes[shell, :]) / (size(field, 1)^2 * size(field, 2))
    end
    transverse = sqrt(shell_power(difference[3]) + shell_power(difference[4]))
    return (; error = _root_mean_square(difference), x, v, E, B, transverse)
end

# An electromagnetic wave with c = 1, polarization E perpendicular to k
# and B = (k/|k|) × E has eigenvalue -i|k|. The projected Euler-Heun pair
# acts on this mode by 1 - iz - z²/2, with z = |k| dt.
function transfer(omega, dt, pair)
    z = -im * omega * dt
    heun = 1 + z + z^2 / 2
    pair === :projected_euler_heun_v1 && return heun
    pair === :projected_euler_heun_icn_v1 && return heun + z^3 / 4
    error("unrecognized vacuum transfer for $pair")
end

function vacuum_wave(st, case, widths, h, duration)
    (; n, L) = case
    D = length(n)
    # The first derivative vanishes at Nyquist on an even grid.
    m = ntuple(d -> (n[d] - 1) ÷ 2, D)
    k = 2π .* m ./ L
    omega = sqrt(sum(abs2, k))
    # The measured grid already includes the effect of any NGP event rule.
    policy = if st isa PlanarNGPEMPICStepper
        Base.structdiff(st.configuration.control, (event_growth = nothing,))
    else
        st.collection.schedule.control
    end
    uniform = transfer(omega, h, policy.pair)^Int(duration / h)
    expected = prod(dt -> transfer(omega, dt, policy.pair), widths)
    exact = cis(-omega * duration)

    # The fixed marker has neither charge nor current density. All cases
    # can therefore use the same continuous shape for the vacuum comparison.
    marker = ParticleSet{D,Float64}(1)
    foreach(x -> fill!(x, 0.0), marker.x)
    marker.weight[1] = 0
    species = [marker]
    model = D == 1 ? EMPIC1D : EMPIC
    retime! = D == 1 ? set_empic1d_schedule! : set_empic_schedule!
    control = merge(policy, (domain = _domain(CIC()),))
    vacuum = model(
        FourierGrid(n, L),
        species;
        c = 1.0,
        mobile = [false],
        shape = CIC(),
        species_dt = [0.0],
        event_budget = 1, # exactly one smooth interval per call
        error_control = control,
    )
    phase(I) = 2 * sum(m[d] * (I[d] - 1) / n[d] for d = 1:D)
    wave = [cispi(phase(I)) for I in CartesianIndices(n)]
    # The gain is monotone over these grids for each pair. Bound the larger
    # endpoint so the embedded estimate stays below the growth threshold.
    amplitude = 1 / (8 * max(1, abs(expected)))
    electric = D == 1 ? vacuum.Ey : vacuum.E[3]
    electric .= amplitude .* real.(wave)
    if D == 1
        vacuum.Bz .= electric
    else
        vacuum.B[1] .= (k[2] / omega) .* electric
        vacuum.B[2] .= (-k[1] / omega) .* electric
        if D == 3
            # Keep E_z as the measured amplitude. Supply the transverse
            # polarization k_y E_y + k_z E_z = 0 and its part of k × E.
            vacuum.E[2] .= (-k[3] / k[2]) .* electric
            vacuum.B[1] .-= (k[3] / omega) .* vacuum.E[2]
            vacuum.B[3] .= (k[1] / omega) .* vacuum.E[2]
        end
    end
    init_empic!(vacuum, species)
    # A recovered NGP horizon can exceed twice the previous flight. There
    # is no crossing in the vacuum that would cause the same recovery.
    # Prescribe each observed width through the public schedule and keep
    # the one-interval budget and the original field tolerances.
    previous = nothing
    for dt in widths
        if previous != dt
            retime!(vacuum; error_control = (; control..., h_min = dt, h_max = dt))
            previous = dt
        end
        step_empic!(vacuum, species, dt)
        vacuum.last_sub_dt[] == dt || error("vacuum interval differs from the measured grid")
    end
    # Project onto the positive Fourier mode of the real traveling wave.
    measured = 2 * sum(conj.(wave) .* electric) / (length(wave) * amplitude)
    isapprox(measured, expected) ||
        error("vacuum transfer differs at h=$h, measured $measured, expected $expected")
    return (
        omega = omega,
        uniform_gain = abs(uniform),
        grid_gain = abs(expected),
        measured_gain = abs(measured),
        transfer_residual = abs(measured - expected),
        uniform_error = abs(uniform - exact),
        grid_error = abs(expected - exact),
    )
end

function sweep(name)
    case = _COUPLED_PROFILES[name]
    (; duration, steps, reference_steps) = _COUPLED_SETTING
    (; n, L, relativistic) = case
    progress(name, :initial)
    initial, particles = _coupled_model(case, duration)
    start = _coupled_state(particles, _coupled_fields(initial))
    plasma = _periodic_plasma(particles, n, L, _spline(case.shape); relativistic)
    progress(name, :reference)
    fine = _continuous_motion(plasma, start, duration, 2 * reference_steps)
    intervals = NamedTuple[]
    rows = map(steps) do h
        progress(name, :coupled, h)
        st, species = _coupled_model(case, duration; h_max = h)
        step_empic!(st, species, duration)
        final = _coupled_state(species, _coupled_fields(st))
        errors = endpoint_errors(plasma, _state_difference(final, fine, L))
        grid = accepted_grid(st, species, duration)
        for (index, dt) in enumerate(grid.dt)
            push!(intervals, (; name, h, index, dt, ngp_crossings = grid.jumps[index]))
        end
        widths = filter(>(0), grid.dt)
        progress(name, :vacuum, h)
        wave = vacuum_wave(st, case, widths, h, duration)
        # Sum of cubed widths divided by elapsed time equals h² on a uniform
        # grid. This records how much the local O(dt³) weights change at jumps.
        row = (;
            name,
            h,
            errors...,
            accepted = length(grid.dt),
            retries = grid.retries,
            ngp_crossings = sum(grid.jumps),
            zero_time = count(iszero, grid.dt),
            min_dt = minimum(widths),
            max_dt = maximum(widths),
            cubic_weight = sum(dt -> dt^3, widths) / sum(widths),
            clock_defect = grid.clock_defect,
            wave...,
        )
        println(row)
        flush(stdout)
        row
    end
    final_errors = [r.error for r in rows]
    ratios = log2.(final_errors[1:end-1] ./ final_errors[2:end])
    slope = _exponent(steps, final_errors)
    limit = _COUPLED_LIMITS.order
    verdict = abs(slope - 2) <= limit ? "PASS" : "FAIL"
    println("[$verdict] $(name)_step_order = $slope, target 2 ± $limit, adjacent orders $ratios")
    path = joinpath("results", "coupled_convergence_$name")
    _write_csv("$path.csv", keys(first(rows)), rows)
    _write_csv("$(path)_intervals.csv", keys(first(intervals)), intervals)
end

function main(args)
    names = isempty(args) ? keys(_COUPLED_CASES) : Tuple(only(_coupled_names(arg)) for arg in args)
    allunique(names) || throw(ArgumentError("repeated coupled case name"))
    foreach(sweep, names)
end

main(ARGS)
end
end
