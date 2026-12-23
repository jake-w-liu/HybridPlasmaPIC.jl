#!/usr/bin/env julia
#
# Case 41: a perpendicular shock between a reflecting wall and a reservoir of the open Hall model.
#
# With resistivity the shock is compared with `PerpShock`, which agrees with Hybrid-VPIC in case
# 28. In a plane with the whole Hall term it must obey the jump conditions of mass, magnetic flux
# and momentum. Both kinds are repeated with a finer mesh, a shorter step, more markers and more
# markers in the plasma that enters. The energy that the scheme creates is measured in every run.

if !isdefined(@__MODULE__, :ValidationCase)
    include(joinpath(@__DIR__, "..", "common.jl"))
end
if !isdefined(@__MODULE__, :_open_shock_history)
    include(joinpath(@__DIR__, "shock.jl"))
end

# Fixed before the first run: scalars as in case 28, the jumps, and the energy that the scheme
# creates relative to the kinetic energy that enters.
const _OPEN_SHOCK_LIMITS = (scalar = 0.05, jump = 0.05, energy = 0.02, resistivity = 0.15)
const _OPEN_SHOCK_SEEDS = (resistive = 1:4, hall = 1:1)
const _OPEN_SHOCK_LAWS = (:mass_flux, :magnetic_flux, :momentum_flux)

# All runs of the case, with the longest first. `PerpShock` uses the cells of the finer mesh.
function _open_shock_plan(settings, seeds)
    plan = Any[]
    for kind in keys(settings), seed in seeds[kind]
        refined = _open_shock_refinements(settings[kind])
        for (name, setting) in pairs(refined)
            push!(plan, (; kind, name, setting, seed))
        end
        kind === :resistive || continue
        push!(plan, (; kind, name = :separate_model, setting = refined.mesh, seed))
    end
    work((; name, setting)) =
        name === :separate_model ? 0 :
        prod(setting.cells) * (setting.markers + 2 * setting.births) * setting.steps
    return sort!(plan; by = work, rev = true)
end

function _open_shock_result((; kind, name, setting, seed))
    if name === :separate_model
        (; Te, Ti, drift, η, length) = _OPEN_SHOCK
        # The model needs an exponent above one. This one changes the pressure like rounding.
        changes = (; Te, Ti, drift, η, length, γe = nextfloat(1.0), setting.markers)
        return (; _shock_run(_local_shock_history(setting.cells[1], seed; changes...))...)
    end
    run = _open_shock_history(kind, setting; seed)
    means, fronts = _shock_run(run.history), _shock_profile_frame(run.history).x
    jumps = _open_shock_jumps(run.history, run.stresses, fronts, means.speed)
    return (; means..., jumps, run.created_energy, run.cost)
end

# The differences of all scalars and profiles from `reference`.
function _open_shock_differences(label, ensemble, reference)
    rows = Any[]
    for name in (:speed, :compression, :overshoot)
        a, b = getfield(ensemble, name).mean, getfield(reference, name).mean
        error = abs(a - b) / abs(b)
        push!(rows, ("$(label)_$name", a, b, "relative", error, _OPEN_SHOCK_LIMITS.scalar))
    end
    for (name, limit) in pairs(_SHOCK_LIMITS)
        error = _shock_difference(String(name), ensemble, reference)
        push!(rows, ("$(label)_$name", error, 0.0, "relative", error, limit))
    end
    return rows
end

function case_41_open_hall_shock(
    artifact_dir::AbstractString;
    settings = _OPEN_SHOCK_SETTINGS,
    seeds = _OPEN_SHOCK_SEEDS,
)
    id = "41_open_hall_shock"
    plan = _open_shock_plan(settings, seeds)
    results = Vector{Any}(undef, length(plan))
    Threads.@threads :greedy for k in eachindex(plan)
        results[k] = _open_shock_result(plan[k])
        (; kind, name, seed) = plan[k]
        println("$kind $name seed=$seed ", Base.structdiff(results[k], (; profile = 0)))
        println("  largest memory so far ", Sys.maxrss() ÷ 10^6, " MB")
        flush(stdout)
    end
    runs(kind, name) = [r for (p, r) in zip(plan, results) if p.kind === kind && p.name === name]
    limits, rows, ensembles = _OPEN_SHOCK_LIMITS, Any[], Any[]
    for kind in keys(settings)
        refined = _open_shock_refinements(settings[kind])
        names = keys(refined)
        # A single run has no standard error.
        means = Dict(name => _shock_ensemble(runs(kind, name)) for name in names)
        for name in names
            push!(ensembles, ("$(kind)_$name", refined[name].cells[1]) => means[name])
            group = runs(kind, name)
            for (i, law) in enumerate(_OPEN_SHOCK_LAWS)
                jump = _shock_mean([r.jumps[i] for r in group])
                push!(rows, ("$(kind)_$(name)_$law", jump, 0.0, "relative", abs(jump), limits.jump))
            end
            created = _shock_mean([r.created_energy for r in group])
            label = "$(kind)_$(name)_created_energy"
            push!(rows, (label, created, 0.0, "relative", abs(created), limits.energy))
            name === :base && continue
            append!(rows, _open_shock_differences("$(kind)_$name", means[name], means[:base]))
        end
        kind === :resistive || continue
        separate = _shock_ensemble(runs(kind, :separate_model))
        push!(ensembles, ("separate_model", refined.mesh.cells[1]) => separate)
        append!(rows, _open_shock_differences("between_models", means[:mesh], separate))
        η, measured = _OPEN_SHOCK.η, means[:mesh].resistivity.mean
        error = abs(measured - η)
        push!(rows, ("resistivity", measured, η, "absolute", error, limits.resistivity))
    end
    mkpath(artifact_dir)
    _write_shock_ensembles(artifact_dir, id, ensembles)
    artifact = joinpath(artifact_dir, "$(id).csv")
    _write_metric_csv(artifact, rows)
    return _metric_rows_to_results(;
        id,
        category = "nonlinear_shock",
        reference_kind = "separate_model",
        reference = "PerpShock with the same equations, and the jump conditions",
        rows,
        artifact,
        notes = "Means over the times 12 to 20, with four seeds in the resistive kind.",
    )
end

VALIDATION_CASE = ValidationCase(
    id = "41_open_hall_shock",
    default = false,
    description = "Perpendicular shock of the open Hall model between a wall and a reservoir.",
    runner = case_41_open_hall_shock,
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
