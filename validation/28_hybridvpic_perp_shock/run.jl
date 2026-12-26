#!/usr/bin/env julia
#
# Case 28: a perpendicular shock in this package and in Hybrid-VPIC with the same equations.
#
# Hybrid-VPIC (LANL, github.com/lanl/vpic-kokkos@hybridVPIC) is an independent hybrid code with
# kinetic ions and fluid electrons. build_vpic.sh builds the pinned source and runs it at two
# resolutions with four seeds each. Both codes drive plasma with β_i = β_e = 1 against a wall at
# four Alfvén speeds, across the field and in one dimension, with the resistivity 0.5, power-law
# electrons and no smoothing. The profiles are compared in the frame of the shock front.
#
# A missing or unreadable result of the external code is a failed check, not a skip.

if !isdefined(@__MODULE__, :ValidationCase)
    include(joinpath(@__DIR__, "..", "common.jl"))
end
using HybridPlasmaPIC, Random
if !isdefined(@__MODULE__, :ReferenceProvenance)
    include(joinpath(@__DIR__, "..", "reference_provenance.jl"))
end
if !isdefined(@__MODULE__, :_ShockProfileSnapshot)
    include(joinpath(@__DIR__, "profiles.jl"))
end

function case_28_hybridvpic_perp_shock(artifact_dir::AbstractString)
    id = "28_hybridvpic_perp_shock"
    artifact = joinpath(artifact_dir, "$(id).csv")
    function finish(rows, notes)
        _write_metric_csv(artifact, rows)
        return _metric_rows_to_results(;
            id,
            category = "external_plasma_code",
            reference_kind = "external_plasma_code",
            reference = "Hybrid-VPIC (lanl/vpic-kokkos@hybridVPIC): perpendicular shock",
            rows,
            artifact,
            notes,
        )
    end
    reference = try
        ReferenceProvenance.ensure_reference("hybridvpic")
    catch err
        err isa ReferenceProvenance.ReferenceFailure || rethrow()
        rows = (("hybridvpic_profile_available_error", 1.0, 0.0, "absolute", 1.0, 0.0),)
        return finish(rows, sprint(showerror, err))
    end
    mkpath(artifact_dir)
    cp(reference.provenance, joinpath(artifact_dir, "$(id)_provenance.toml"); force = true)

    (; files, resolutions, seeds) = _shock_plan((reference.output, reference.companions...))
    ensembles = Pair{Tuple{String,Int},Any}[]
    for code in ("hybridvpic", "local"), cells in resolutions
        runs = map(seeds) do seed
            history = if code == "hybridvpic"
                snapshots = _read_vpic_shock_history(files[cells, seed], cells)
                filter(s -> round(Int, s.time) in _SHOCK_PROFILE_TIMES, snapshots)
            else
                _local_shock_history(cells, seed)
            end
            run = _shock_run(history; keep_series = true)
            _write_shock_series(artifact_dir, id, code, cells, seed, run)
            println("$code cells=$cells seed=$seed ", _shock_scalars(run))
            run
        end
        temporal_rms = _shock_profile_summary([run.temporal_rms for run in runs])
        push!(ensembles, (code, cells) => (; _shock_ensemble(runs)..., temporal_rms))
    end
    _write_shock_ensembles(artifact_dir, id, ensembles)
    _write_shock_rms(artifact_dir, id, ensembles)

    of = Dict(ensembles)
    coarse, fine = first(resolutions), last(resolutions)
    ours, theirs = of["local", fine], of["hybridvpic", fine]
    rows = Any[]
    for name in (:speed, :compression, :overshoot)
        a, b = getfield(ours, name).mean, getfield(theirs, name).mean
        push!(rows, ("$(name)_between_codes", a, b, "relative", abs(a - b) / abs(b), 0.05))
    end
    # Both codes must apply the resistivity of the case.
    for (code, e) in (("local", ours), ("hybridvpic", theirs))
        measured, η = e.resistivity.mean, _SHOCK.η
        push!(rows, ("$(code)_resistivity", measured, η, "absolute", abs(measured - η), 0.15))
    end
    for observable in _SHOCK_PROFILE_COLUMNS
        name = Symbol(observable)
        scale = get(_SHOCK_CONTROL_SCALES, name, name)
        relative_to, limit = String(scale), _SHOCK_LIMITS[scale]
        for (label, a, b) in (
            ("between_codes", ours, theirs),
            ("local_convergence", of["local", coarse], ours),
            ("hybridvpic_convergence", of["hybridvpic", coarse], theirs),
        )
            difference = _shock_difference(observable, a, b; relative_to)
            push!(rows, ("$(observable)_$label", difference, 0.0, "relative", difference, limit))
            # Apply the same absolute profile budget to fluctuations about each seed's mean.
            spread = _shock_difference(observable, a, b; statistic = :temporal_rms, relative_to)
            metric = "$(observable)_temporal_rms_$label"
            push!(rows, (metric, spread, 0.0, "relative", spread, limit))
        end
    end
    # The kinetic shock compresses less than the fluid one at the same Mach number.
    MA = _SHOCK.drift + theirs.speed.mean
    upstream = MHDState(1.0, MA, 0.0, _SHOCK.Te + _SHOCK.Ti, 0.0, 1.0)
    fluid = rankine_hugoniot(upstream, 5 / 3).X
    compression = theirs.compression.mean
    push!(
        rows,
        (
            "hybridvpic_compression_below_fluid",
            compression,
            fluid,
            "margin",
            max(0.0, compression - fluid),
            0.0,
        ),
    )
    return finish(
        rows,
        "Shock-frame means and temporal fluctuations from times 12 to 20 on four seeds.",
    )
end

_shock_scalars((; speed, compression, overshoot, resistivity, front_rms)) =
    (; speed, compression, overshoot, resistivity, front_rms)

VALIDATION_CASE = ValidationCase(
    id = "28_hybridvpic_perp_shock",
    default = false,
    description = "Perpendicular shock with the same equations in this package and in Hybrid-VPIC.",
    runner = case_28_hybridvpic_perp_shock,
)

if abspath(PROGRAM_FILE) == @__FILE__
    exit(
        _run_single_case_main(
            VALIDATION_CASE,
            ARGS;
            default_artifact_dir = joinpath(@__DIR__, "artifacts"),
        ),
    )
end
