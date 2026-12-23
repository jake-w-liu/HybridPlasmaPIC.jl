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

# Fixed before the first run of this package. A separate linear program with the same differences
# and markers gives the errors 0.051 and 0.048 for the velocity and the field in the circle on
# 25 x 37 nodes, 0.082 and 0.041 in the shaped section, and orders of about 1.75. The relative
# error of the means of the gas from the number of its ions is about 0.3%.
const _ANNULUS_LIMITS = (
    order = 0.5,
    energy = 0.01,
    reference = 0.005,
    steps = 0.002,
    markers = 0.02,
    gas = 0.02,
)

_annulus_wave(mode, section) = (; _ANNULUS_WAVE..., mode, section)
const _ANNULUS_WAVES = (
    ring = (
        wave = _annulus_wave(0, _ANNULUS_CIRCLE),
        meshes = ((13, 19, 3), (17, 25, 3), (25, 37, 3), (33, 49, 3)),
        per_cell = (2, 2, 1),
        limits = (velocity = 0.04, field = 0.04),
    ),
    circle = (
        wave = _annulus_wave(1, _ANNULUS_CIRCLE),
        meshes = ((13, 19, 13), (17, 25, 17), (25, 37, 25)),
        per_cell = (2, 2, 2),
        limits = (velocity = 0.065, field = 0.065),
    ),
    shaped = (
        wave = _annulus_wave(1, _ANNULUS_SHAPE),
        meshes = ((13, 19, 13), (17, 25, 17), (25, 37, 25)),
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

function case_44_toroidal_annulus_walls(artifact_dir::AbstractString)
    id = "44_toroidal_annulus_walls"
    mkpath(artifact_dir)
    # The change of the solution between two sets of nodes, at the places of the smaller set.
    references = map(collect(_ANNULUS_WAVES)) do (; wave)
        coarse, fine = (_annulus_wave_reference(wave, nodes) for nodes in _ANNULUS_NODES)
        difference = total = 0.0
        for r in coarse.r, θ in coarse.θ, ϕ in (0.0, π / 2)
            exact = _annulus_wave_at(fine, r, θ, ϕ)
            difference += sum(abs2, _annulus_wave_at(coarse, r, θ, ϕ) .- exact)
            total += sum(abs2, exact)
        end
        (; fine, change = sqrt(difference / total))
    end

    jobs = Any[(0, _ANNULUS_GAS)]
    for (k, wave) in enumerate(_ANNULUS_WAVES)
        append!(jobs, [(k, setting) for setting in _annulus_settings(wave)])
    end
    # The gas takes about as long as the longest wave.
    work((k, run)) = k == 0 ? Inf : prod(run.cells) * prod(run.per_cell) * run.steps
    results = Vector{Any}(undef, length(jobs))
    Threads.@threads :greedy for n in sort(eachindex(jobs); by = n -> work(jobs[n]), rev = true)
        k, run = jobs[n]
        results[n] = k == 0 ? _annulus_gas_run(run) : _annulus_wave_run(run, references[k].fine)
        name = k == 0 ? "gas" : keys(_ANNULUS_WAVES)[k]
        println(name, " ", run.cells, " ", results[n])
        flush(stdout)
    end

    rows, costs = Any[], Any[]
    for (k, name) in enumerate(keys(_ANNULUS_WAVES))
        own = findall(job -> job[1] == k, jobs)
        (; change) = references[k]
        append!(rows, _annulus_wave_rows(name, _ANNULUS_WAVES[name], results[own], change))
        for n in own
            (; velocity, field, energy, cost) = results[n]
            size = join(jobs[n][2].cells, "x")
            push!(costs, (name, size, values(cost)..., velocity, field, energy))
        end
    end
    append!(rows, _annulus_gas_rows(_ANNULUS_GAS, results[1]))
    size = join(_ANNULUS_GAS.cells, "x")
    push!(costs, ("gas", size, values(results[1].cost)..., NaN, NaN, NaN))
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
        notes = "Three waves on up to four meshes and one gas between diffuse walls.",
    )
end

VALIDATION_CASE = ValidationCase(
    id = "44_toroidal_annulus_walls",
    default = false,
    description = "Waves and a rotating gas between the walls of a toroidal annulus.",
    runner = case_44_toroidal_annulus_walls,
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
