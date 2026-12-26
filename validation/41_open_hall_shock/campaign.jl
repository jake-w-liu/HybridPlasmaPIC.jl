# All runs and checks of a shock of the open Hall model, for cases 41 and 45.
#
# Every kind of shock is repeated with a finer mesh, a shorter step, more markers and more markers
# in the plasma that enters. The energy that the scheme creates is measured in every run.
if !isdefined(@__MODULE__, :ValidationCase)
    include(joinpath(@__DIR__, "..", "common.jl"))
end
if !isdefined(@__MODULE__, :_open_shock_history)
    include(joinpath(@__DIR__, "shock.jl"))
end

# Fixed before the first run: scalars as in case 28, the jumps, and the energy that the scheme
# creates relative to the kinetic energy that enters.
const _OPEN_SHOCK_LIMITS = (scalar = 0.05, jump = 0.05, energy = 0.02, resistivity = 0.15)
const _OPEN_SHOCK_LAWS = (:mass_flux, :magnetic_flux, :momentum_flux, :faraday_flux)

# All runs of the case. The short ones of `PerpShock`, with the cells and the steps of the finer
# mesh, come first, so that an error in them shows at once. The others follow, the longest first.
function _open_shock_plan(settings, seeds)
    plan = Any[]
    for kind in keys(settings), seed in seeds[kind]
        refined = _open_shock_refinements(settings[kind])
        for (name, setting) in pairs(refined)
            push!(plan, (; kind, name, setting, seed))
        end
        kind === :resistive || continue
        for name in (:separate_model, :zero_flux_model)
            push!(plan, (; kind, name, setting = refined.mesh, seed))
        end
    end
    work((; name, setting)) =
        name in (:separate_model, :zero_flux_model) ? typemax(Int) :
        prod(setting.cells) * (setting.markers + 2 * setting.births) * setting.steps
    return sort!(plan; by = work, rev = true)
end

function _open_shock_reference(setting, seed; advance! = step_shock!)
    (; Te, Ti, drift, η, length) = _OPEN_SHOCK
    # The model needs an exponent above one. This one changes the pressure like rounding.
    exponent = nextfloat(1.0)
    changes = (; Te, Ti, drift, η, length, γe = exponent, setting.markers, setting.steps)
    return _shock_run(_local_shock_history(setting.cells[1], seed; advance!, changes...))
end

# Keep the three-point Laplacian, but match the zero exterior resistive
# flux of the open Hall model at the wall and the reservoir.
_zero_flux_shock_step!(sh, ps, dt; NB, injector) =
    step_shock!(sh, ps, dt; NB, injector, resistive_boundary = :zero_flux)

function _open_shock_result((; kind, name, setting, seed))
    name === :separate_model && return _open_shock_reference(setting, seed)
    name === :zero_flux_model &&
        return _open_shock_reference(setting, seed; advance! = _zero_flux_shock_step!)
    run = _open_shock_history(kind, setting; seed)
    means, fronts = _shock_run(run.history), _shock_profile_frame(run.history).x
    jumps = _open_shock_jumps(run.history, run.stresses, run.electric, fronts, means.speed)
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

function _open_shock_runs(plan; record = nothing)
    results = Vector{Any}(undef, length(plan))
    Threads.@threads :greedy for k in eachindex(plan)
        results[k] = _open_shock_result(plan[k])
        isnothing(record) || record(plan[k], results[k])
        (; kind, name, seed) = plan[k]
        println("$kind $name seed=$seed ", Base.structdiff(results[k], (; profile = 0)))
        println("  largest memory so far ", Sys.maxrss() ÷ 10^6, " MB")
        flush(stdout)
    end
    return results
end

# Both single-host and independently scheduled seeds enter this exact ordering.
function _open_shock_campaign(
    id,
    artifact_dir::AbstractString;
    settings,
    seeds,
    reference_kind,
    reference,
    measure = _open_shock_runs,
)
    plan = _open_shock_plan(settings, seeds)
    results = measure(plan)
    length(results) == length(plan) || error("incomplete shock campaign")
    runs(kind, name) = [r for (p, r) in zip(plan, results) if p.kind === kind && p.name === name]
    limits, rows, ensembles = _OPEN_SHOCK_LIMITS, Any[], Any[]
    matched = Any[]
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

        # Retain the original comparison and all of its limits. The additional
        # rows use the same metric and the independent zero-flux profile.
        zero_flux = _shock_ensemble(runs(kind, :zero_flux_model))
        push!(ensembles, ("zero_flux_model", refined.mesh.cells[1]) => zero_flux)
        append!(matched, _open_shock_differences("zero_flux", means[:mesh], zero_flux))
    end
    mkpath(artifact_dir)
    _write_shock_ensembles(artifact_dir, id, ensembles)
    artifact = joinpath(artifact_dir, "$(id).csv")
    _write_metric_csv(artifact, vcat(rows, matched))
    results = _metric_rows_to_results(;
        id,
        category = "nonlinear_shock",
        reference_kind,
        reference,
        rows,
        artifact,
        notes = "Means over the times 12 to 20.",
    )
    isempty(matched) && return results
    extra = _metric_rows_to_results(;
        id,
        category = "nonlinear_shock",
        reference_kind,
        reference = "PerpShock with zero exterior resistive flux and a three-point Laplacian",
        rows = matched,
        artifact,
        notes = "Means over the times 12 to 20.",
    )
    return vcat(results, extra)
end
