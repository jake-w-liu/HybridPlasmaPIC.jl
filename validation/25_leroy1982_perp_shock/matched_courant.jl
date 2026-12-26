#!/usr/bin/env julia

# The smallest resistivity in Table 2. This sensitivity study is separate from the 24 checks
# in run.jl. The paper gives no uncertainty for this row, and even the finest cell spans
# several resistive lengths.
include(joinpath(@__DIR__, "run.jl"))

function leroy_matched_courant(artifact_dir)
    published = (1.5, 0.55, 0.23)
    MA, eta_table = 6.0, _LEROY_UNRESOLVED
    length_eta = _LEROY_FREQUENCY_RATIO * eta_table / MA
    records = Tuple[]
    # Repeat the original half-cell run too. At the same dx and particle count it isolates
    # the effect of keeping the old dt instead of matching the inflow Courant number.
    for (cells, steps) in ((1, 1), (2, 1), (2, 2), (4, 4), (8, 8))
        dx, dt, particles = 0.15 / cells, 0.005 / steps, 20_000 * cells
        # _leroy_history fits a whole number of steps in each sample interval and caps dt
        # for magnetic diffusion. Neither operation may change the requested step here.
        dt <= dx^2 / (2 * MA * length_eta) && 0.1 / ceil(Int, 0.1 / dt) == dt ||
            error("The requested time step would be changed before the run")
        cfl = MA * dt / dx
        run = cells == steps ? "matched_cfl_$cells" : "fixed_dt_$cells"
        histories = Vector{Vector{NTuple{3,Float64}}}(undef, 8)
        Threads.@threads for seed in eachindex(histories)
            histories[seed] = _leroy_history(; MA, eta_table, seed, dx, dt, particles)
        end
        average = _leroy_average(histories)
        _write_leroy_histories(artifact_dir, run, histories)
        for (name, q, value, limit) in zip(_LEROY_NAMES, average, published, _LEROY_TABLE2_LIMITS)
            push!(
                records,
                (
                    run,
                    dx,
                    dt,
                    particles,
                    cfl,
                    dx / length_eta,
                    name,
                    q.value,
                    q.error,
                    q.rms,
                    value,
                    abs(q.value - value),
                    limit,
                ),
            )
            println(rpad(run, 18), rpad(name, 20), q)
        end
        flush(stdout)
    end
    return _write_csv(
        joinpath(artifact_dir, "25_leroy1982_courant.csv"),
        (
            "run",
            "dx",
            "dt",
            "particles",
            "V1_dt_over_dx",
            "dx_over_resistive_length",
            "quantity",
            "mean",
            "standard_error",
            "rms_in_time",
            "published",
            "absolute_error",
            "limit_for_other_rows",
        ),
        records,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    options = _parse_single_artifact_args(
        ARGS;
        default_artifact_dir = joinpath(@__DIR__, "artifacts", "courant"),
    )
    leroy_matched_courant(options.artifact_dir)
end
