#!/usr/bin/env julia
#
# Case 44: waves and a rotating gas between the walls of a toroidal annulus.
#
# Small waves of a cold plasma between conducting walls follow the linear equations, which
# reference.jl solves without the simulated model. A gas between two diffuse walls that turn
# together takes the density, the velocity and the temperature of a rigid rotation.

if !isdefined(@__MODULE__, :ValidationCase)
    include(joinpath(@__DIR__, "..", "common.jl"))
end
if !isdefined(@__MODULE__, :_ANNULUS_SHAPE)
    include(joinpath(@__DIR__, "reference.jl"))
end
if !isdefined(@__MODULE__, :_ANNULUS_WAVE)
    include(joinpath(@__DIR__, "annulus.jl"))
end

# Fixed before the first run of this package. The relative error of the means of the gas from the
# number of its ions is about 0.3%.
const _ANNULUS_LIMITS =
    (order = 0.5, energy = 0.01, reference = 0.005, steps = 0.002, markers = 0.02, gas = 0.02)

_annulus_wave(mode, section) = (; _ANNULUS_WAVE..., mode, section)
# The model interpolates the Cartesian components of vectors, which turn along the torus. A wave
# without any change along the torus therefore needs a fine mesh in ϕ, too.
const _ANNULUS_MESHES = ((13, 19, 13), (17, 25, 17), (25, 37, 25), (33, 49, 33))
const _ANNULUS_WAVES = (
    ring = (
        wave = _annulus_wave(0, _ANNULUS_CIRCLE),
        meshes = _ANNULUS_MESHES,
        per_cell = (2, 2, 1),
        limits = (velocity = 0.04, field = 0.04),
    ),
    circle = (
        wave = _annulus_wave(1, _ANNULUS_CIRCLE),
        meshes = _ANNULUS_MESHES,
        per_cell = (2, 2, 2),
        limits = (velocity = 0.065, field = 0.065),
    ),
    shaped = (
        wave = _annulus_wave(1, _ANNULUS_SHAPE),
        meshes = _ANNULUS_MESHES,
        per_cell = (2, 2, 2),
        limits = (velocity = 0.1, field = 0.065),
    ),
)
const _ANNULUS_NODES = ((15, 23), (18, 29))

# The settings of all runs of a wave: its meshes, and the second mesh with twice the number of steps
# and with twice the number of markers in both directions of the section.
function _annulus_settings((; meshes, per_cell))
    setting(cells) = (; cells, per_cell, steps = _annulus_wave_steps(cells))
    settings, base = map(setting, collect(meshes)), setting(meshes[2])
    push!(settings, (; base..., steps = 2base.steps))
    push!(settings, (; base..., per_cell = (2, 2, 1) .* per_cell))
    return settings
end

function _annulus_wave_rows(label, (; meshes, limits), results, change)
    (; order, energy, reference, steps, markers) = _ANNULUS_LIMITS
    rows = Any[]
    add!(name, a, b, kind, error, limit) = push!(rows, ("$(label)_$name", a, b, kind, error, limit))
    add!("reference_change", change, 0.0, "relative", change, reference)
    last_mesh = length(meshes)
    coarse, fine, more_steps, more_markers = results[(last_mesh-1):(last_mesh+2)]
    refinement = log((meshes[end][1] - 1) / (meshes[end-1][1] - 1))
    for quantity in (:velocity, :field)
        error, base = fine[quantity], results[2][quantity]
        add!(quantity, error, 0.0, "relative", error, limits[quantity])
        measured = log(coarse[quantity] / error) / refinement
        add!("$(quantity)_order", measured, 2.0, "absolute", abs(measured - 2), order)
        a, b = more_steps[quantity], more_markers[quantity]
        add!("$(quantity)_steps", a, base, "absolute", abs(a - base), steps)
        add!("$(quantity)_markers", b, base, "absolute", abs(b - base), markers)
    end
    add!("energy_change", fine.energy, 0.0, "relative", abs(fine.energy), energy)
    return rows
end

function _annulus_gas_rows(gas, result)
    rows = Any[]
    exact = _annulus_gas_shares(gas, gas.edges)
    for bin in eachindex(exact)
        for (name, a, b) in (
            ("share", result.shares[bin], exact[bin]),
            ("speed", result.speeds[bin], 1.0),
            ("temperature", result.temperatures[bin], 1.0),
        )
            push!(rows, ("gas_$(name)_$bin", a, b, "relative", abs(a - b) / b, _ANNULUS_LIMITS.gas))
        end
    end
    push!(rows, ("gas_field", result.field, 0.0, "absolute", result.field, 0.0))
    return rows
end

# The change of the solution between two sets of nodes, at the places of the smaller set.
function _annulus_references(wave, resolutions)
    coarse, fine = (_annulus_wave_reference(wave, nodes) for nodes in resolutions)
    difference = total = 0.0
    for r in coarse.r, θ in coarse.θ, ϕ in (0.0, π / 2)
        exact = _annulus_wave_at(fine, r, θ, ϕ)
        difference += sum(abs2, _annulus_wave_at(coarse, r, θ, ϕ) .- exact)
        total += sum(abs2, exact)
    end
    return (; fine, change = sqrt(difference / total))
end

function _annulus_parts(part)
    names = (keys(_ANNULUS_WAVES)..., :gas)
    isempty(part) && return names
    name = Symbol(part)
    name in names || throw(ArgumentError("unknown case 44 part $part"))
    return (name,)
end

function case_44_toroidal_annulus_walls(
    artifact_dir::AbstractString;
    parts = _annulus_parts(""),
    waves = _ANNULUS_WAVES,
    gas = _ANNULUS_GAS,
    resolutions = _ANNULUS_NODES,
)
    id = "44_toroidal_annulus_walls"
    isempty(parts) && throw(ArgumentError("case 44 needs at least one comparison"))
    mkpath(artifact_dir)
    references = Dict{Symbol,NamedTuple}()
    jobs = Tuple{Symbol,NamedTuple}[]
    for name in parts
        if name === :gas
            push!(jobs, (name, gas))
        else
            wave = waves[name]
            references[name] = _annulus_references(wave.wave, resolutions)
            append!(jobs, [(name, setting) for setting in _annulus_settings(wave)])
        end
    end
    # Start the gas and the largest waves first when running the full campaign.
    work((name, run)) = name === :gas ? Inf : prod(run.cells) * prod(run.per_cell) * run.steps
    results = Vector{Any}(undef, length(jobs))
    Threads.@threads :greedy for n in sort(eachindex(jobs); by = n -> work(jobs[n]), rev = true)
        name, run = jobs[n]
        println("starting $name $(run.cells), markers per cell $(run.per_cell)")
        flush(stdout)
        results[n] =
            name === :gas ? _annulus_gas_run(run) : _annulus_wave_run(run, references[name].fine)
        println(name, " ", run.cells, " ", results[n], " peak RSS in bytes ", Sys.maxrss())
        flush(stdout)
    end

    rows, costs = Any[], Any[]
    for name in parts
        own = findall(job -> first(job) === name, jobs)
        if name === :gas
            result = results[only(own)]
            append!(rows, _annulus_gas_rows(gas, result))
            push!(costs, (name, join(gas.cells, "x"), values(result.cost)..., NaN, NaN, NaN))
            continue
        end
        (; change) = references[name]
        append!(rows, _annulus_wave_rows(name, waves[name], results[own], change))
        for n in own
            (; velocity, field, energy, cost) = results[n]
            size = join(jobs[n][2].cells, "x")
            push!(costs, (name, size, values(cost)..., velocity, field, energy))
        end
    end
    header = ("run", "nodes", "markers", "steps", "seconds", "velocity", "field", "energy_change")
    _write_csv(joinpath(artifact_dir, "$(id)_runs.csv"), header, costs)

    artifact = joinpath(artifact_dir, "$(id).csv")
    _write_metric_csv(artifact, rows)
    return _metric_rows_to_results(;
        id,
        category = "toroidal_annulus",
        reference_kind = "independent_linear_solution",
        reference = "Linear cold Hall equations between conducting walls; a rigidly rotating gas",
        rows,
        artifact,
        notes = "This artifact covers $(join(parts, ", ")).",
    )
end

function _annulus_case(part)
    parts = _annulus_parts(part)
    return ValidationCase(
        id = "44_toroidal_annulus_walls",
        default = false,
        description = "Waves and a rotating gas between the walls of a toroidal annulus.",
        runner = directory -> case_44_toroidal_annulus_walls(directory; parts),
    )
end

VALIDATION_CASE = _annulus_case("")

if abspath(PROGRAM_FILE) == @__FILE__
    exit(
        _run_single_case_main(
            _annulus_case(get(ENV, "HPIC_ANNULUS_PART", "")),
            ARGS;
            default_artifact_dir = joinpath(@__DIR__, "artifacts"),
        ),
    )
end
