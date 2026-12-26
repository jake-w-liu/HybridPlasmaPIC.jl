#!/usr/bin/env julia
#
# Case 25: the perpendicular shocks of Leroy, Winske, Goodrich, Wu and Papadopoulos (1982),
# J. Geophys. Res. 87(A7), 5081-5094, doi:10.1029/JA087iA07p05081.
# published.jl compares with Tables 1, 2 and 4 and Figure 10. The runs here check
# run_perp_shock_leroy, a coarser setup of the same shock in its rest frame: plasma enters at
# x = Lx, and a thermal reservoir takes the ions that leave at x = 0.

if !isdefined(@__MODULE__, :ValidationCase)
    include(joinpath(@__DIR__, "..", "common.jl"))
end
using HybridPlasmaPIC
if !isdefined(@__MODULE__, :_leroy_published_rows)
    include(joinpath(@__DIR__, "published.jl"))
end

function case_25_leroy1982_perp_shock(
    artifact_dir::AbstractString;
    fixed_states = :none,
    reinjection = :fixed_offset,
)
    id = "25_leroy1982_perp_shock"
    cfg = (β = 1.0, N = 320, nppc = 96, nsteps = 1000, Lx = 200.0, t_avg_start = 8.0)
    r4 = run_perp_shock_leroy(; MA = 4.0, seed = 1, cfg...)
    r6 = run_perp_shock_leroy(; MA = 6.0, seed = 1, cfg...)
    r8 = run_perp_shock_leroy(; MA = 8.0, seed = 1, cfg...)

    frame_err = maximum(abs(r.M_real - MA) / MA for (r, MA) in ((r4, 4.0), (r6, 6.0), (r8, 8.0)))
    comp_err = maximum(abs(r.compression - r.X_rh) / r.X_rh for r in (r4, r6, r8))         # downstream holds the fluid RH state
    alpha_trend = (r4.reflected_flux < r6.reflected_flux < r8.reflected_flux) ? 0.0 : 1.0
    compression_m6_rel = abs(r6.compression - r6.X_rh) / r6.X_rh

    artifact = joinpath(artifact_dir, "$(id).csv")
    rows = (
        ("frame_M_real_rel_error", frame_err, 0.0, "relative", frame_err, 0.02),
        ("downstream_vs_fluidRH_rel_error", comp_err, 0.0, "relative", comp_err, 0.08),
        ("reflected_fraction_rises_with_MA", alpha_trend, 0.0, "absolute", alpha_trend, 0.0),
        (
            "compression_MA6_vs_fluidRH_rel_error",
            r6.compression,
            r6.X_rh,
            "relative",
            compression_m6_rel,
            0.03,
        ),
        _leroy_published_rows(artifact_dir; fixed_states, reinjection)...,
    )
    _write_metric_csv(artifact, rows)
    return _metric_rows_to_results(
        id = id,
        category = "published_shock_benchmark",
        reference_kind = "literature_digitized",
        reference = "Leroy et al. 1982 JGR 87(A7):5081, doi:10.1029/JA087iA07p05081 (Tables 1, 2, 4, Fig 10)",
        rows = rows,
        artifact = artifact,
        notes = "Eight seeds per published comparison, fixed_states=$fixed_states, reinjection=$reinjection. Figure 10 averages times 2–10.2. The other runs use 2–9.6. Four coarse driver checks use the default baths.",
    )
end

VALIDATION_CASE = ValidationCase(
    id = "25_leroy1982_perp_shock",
    default = false,
    description = "Perpendicular shocks of Leroy et al. 1982: overshoot, potential and reflected fraction.",
    runner = case_25_leroy1982_perp_shock,
)

if abspath(PROGRAM_FILE) == @__FILE__
    args = copy(ARGS)
    flags = Set{String}()
    while !isempty(args) && first(args) in ("--fixed-states", "--remaining-drift")
        flag = popfirst!(args)
        flag in flags && error("Repeated option $flag")
        push!(flags, flag)
    end
    fixed = "--fixed-states" in flags
    drift = "--remaining-drift" in flags
    selected = ValidationCase(
        id = VALIDATION_CASE.id,
        default = false,
        description = VALIDATION_CASE.description,
        runner = dir -> case_25_leroy1982_perp_shock(
            dir;
            fixed_states = fixed ? :both : :none,
            reinjection = drift ? :remaining_drift : :fixed_offset,
        ),
    )
    output = joinpath(@__DIR__, "artifacts")
    drift && (output = joinpath(output, "remaining_drift"))
    fixed && (output = joinpath(output, "fixed"))
    exit(_run_single_case_main(selected, args; default_artifact_dir = output))
end
