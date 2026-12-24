#!/usr/bin/env julia
#
# Case 47: collisions bring protons, He++ and electrons of the hybrid model to one temperature and
# one velocity.
#
# reference.jl solves the kinetic equation of the ions and the equations of the drifts without the
# simulated model.
using HybridPlasmaPIC, Random, Statistics

if !isdefined(@__MODULE__, :ValidationCase)
    include(joinpath(@__DIR__, "..", "common.jl"))
end
if !isdefined(@__MODULE__, :_RELAX_IONS)
    include(joinpath(@__DIR__, "reference.jl"))
end

# Fixed before the first run. The limits hold at every output time. Temperatures and fourth moments
# are relative to the reference, drifts to the difference of the two drifts at the start, and the
# conserved sums to their values at the start or, for the momentum, to that of the protons alone.
const _RELAX_LIMITS =
    (temperature = 0.02, shape = 0.02, drift = 0.01, energy = 0.01, momentum = 1e-3)

# Hot He++ in cooler protons and electrons. All collisions have the same Coulomb logarithm.
const _RELAX_HEAT = (
    kind = :temperatures,
    temperatures = (0.3, 1.2),
    electron_temperature = 0.6,
    drifts = (0.0, 0.0),
    electron_mass = 1 / 25,
    logarithm = 10.0,
    epsilon0 = sqrt(10),
    cells = 32,
    protons_per_cell = 8192, # and one eighth of it for He++, so all markers have one weight
    dt = 0.05,
    seed = 1,
)
# He++ that drifts through the protons, with collisions between ions and electrons only.
const _RELAX_DRIFT = (;
    _RELAX_HEAT...,
    kind = :drifts,
    temperatures = (0.3, 0.6),
    electron_temperature = 0.2,
    drifts = (-0.2, 0.6),
    protons_per_cell = 2048,
    resistivity = 0.005,
    logarithm = 0.0,
)
const _RELAX_RUNS = (
    heat = _RELAX_HEAT,
    heat_seed = (; _RELAX_HEAT..., seed = 2),
    heat_steps = (; _RELAX_HEAT..., dt = 0.025),
    heat_markers = (; _RELAX_HEAT..., protons_per_cell = 16384),
    drift = _RELAX_DRIFT,
    drift_steps = (; _RELAX_DRIFT..., dt = 0.025),
)
const _RELAX_TIMES = 0:4:40

function _relaxation_reference(setting, times; scale = 1.0)
    solve = setting.kind === :drifts ? _relaxed_drifts : _relaxed_temperatures
    return solve(setting, times; scale)
end

# Ions at equal distances. Their velocities have exactly the wanted means and temperatures.
function _relaxing_ions(setting, grid)
    rng, (; n, q, m) = Xoshiro(setting.seed), _RELAX_IONS
    per_cell = (setting.protons_per_cell, setting.protons_per_cell ÷ 8)
    parts = zip(n, q, m, per_cell, setting.temperatures, setting.drifts)
    return map(collect(parts)) do (density, charge, mass, number, temperature, drift)
        ps = ParticleSet{1,Float64}(number * grid.n[1]; q = charge, m = mass)
        load_lattice_1d!(ps, 0.0, grid.L[1])
        set_density_weight!(ps, density, grid)
        for (v, mean_velocity) in zip(ps.v, (drift, 0, 0))
            randn!(rng, v)
            v .-= mean(v)
            v .= mean_velocity .+ v .* sqrt(temperature / mass / mean(abs2, v))
        end
        ps
    end
end

function _relaxing_plasma(setting)
    grid = FourierGrid((setting.cells,), (Float64(setting.cells),))
    ions, closure = _relaxing_ions(setting, grid), TransportElectrons(5 / 3)
    model, exchange = if setting.kind === :drifts
        CoulombHybridModel(closure; setting.resistivity),
        ElectronIonThermalExchange(; coulomb_log = :resistivity)
    else
        (; electron_mass, logarithm) = setting
        HybridModel(closure), ElectronIonThermalExchange(; electron_mass, coulomb_log = logarithm)
    end
    inner = HybridStepper(grid, model, CIC(), 0)
    fill!(inner.fields.B[1], 1)
    fill!(inner.fields.pe, setting.electron_temperature)
    st = CollisionalHybridStepper(
        inner,
        ions;
        setting.dt,
        rng = Xoshiro(setting.seed + 100),
        coulomb_log = setting.logarithm,
        setting.epsilon0,
        weight_to_number = 1,
        electron_ion = exchange,
    )
    return init!(st, ions), ions
end

# The mean velocity, the temperature, and the ratio of the fourth moment to that of a Maxwellian.
function _velocity_moments(ps)
    drift = map(mean, ps.v)
    squares = sum(abs2.(v .- u) for (v, u) in zip(ps.v, drift))
    second = mean(squares)
    return drift, ps.m * second / 3, 3 / 5 * mean(abs2, squares) / second^2
end

function _relaxation_row(st, ions)
    (; pe, B) = st.inner.fields
    (protons, helium), extent = map(_velocity_moments, ions), st.inner.g.L[1]
    mass(ps) = ps.m * sum(ps.weight) / extent
    kinetic = sum(ps -> mass(ps) * sum(mean.(abs2, ps.v)) / 2, ions)
    return (
        proton_drift = protons[1][1],
        helium_drift = helium[1][1],
        proton_temperature = protons[2],
        helium_temperature = helium[2],
        proton_shape = protons[3],
        helium_shape = helium[3],
        electron_temperature = mean(pe),
        energy = kinetic + 3 / 2 * mean(pe) + sum(b -> mean(abs2, b), B) / 2 - 1 / 2,
        momentum = sum(ps -> mass(ps) * mean(ps.v[1]), ions),
    )
end

function _relaxation_history(setting, times)
    st, ions = _relaxing_plasma(setting)
    steps = round(Int, step(times) / setting.dt)
    steps * setting.dt ≈ step(times) || throw(ArgumentError("dt must divide the output interval"))
    rows, started = [_relaxation_row(st, ions)], time()
    for _ in times[2:end]
        foreach(_ -> step!(st, ions, st.dt), 1:steps)
        push!(rows, _relaxation_row(st, ions))
    end
    columns = NamedTuple{keys(rows[1])}(Tuple(getindex.(rows, k) for k in eachindex(rows[1])))
    return (; columns, seconds = time() - started)
end

# The largest deviations from the reference, with their limits.
function _relaxation_deviations(setting, columns, reference)
    (; temperature, shape, drift) = _RELAX_LIMITS
    slip = setting.drifts[2] - setting.drifts[1]
    return map(collect(keys(reference))) do name
        limit, unit =
            endswith(string(name), "drift") ? (drift, slip) :
            endswith(string(name), "shape") ? (shape, reference[name]) :
            (temperature, reference[name])
        deviation = maximum(abs, (columns[name] .- reference[name]) ./ unit)
        (; name, deviation, limit)
    end
end

function _relaxation_rows(label, setting, columns, reference)
    deviations = _relaxation_deviations(setting, columns, reference)
    rows = Any[]
    for (; name, deviation, limit) in deviations
        ending = (columns[name][end], reference[name][end])
        push!(rows, ("$(label)_$name", ending..., "largest", deviation, limit))
    end
    (; energy, momentum) = columns
    change, limit = maximum(abs, energy ./ energy[1] .- 1), _RELAX_LIMITS.energy
    push!(rows, ("$(label)_energy", energy[end], energy[1], "largest", change, limit))
    unit = _RELAX_IONS.n[1] * sqrt(setting.temperatures[1])
    change, limit = maximum(abs, momentum .- momentum[1]) / unit, _RELAX_LIMITS.momentum
    push!(rows, ("$(label)_momentum", momentum[end], momentum[1], "largest", change, limit))
    return rows
end

function case_47_collisional_relaxation(
    artifact_dir::AbstractString;
    runs = _RELAX_RUNS,
    times = _RELAX_TIMES,
)
    id = "47_collisional_relaxation"
    mkpath(artifact_dir)
    rows = Any[]
    references = Dict{Symbol,Any}()
    for setting in runs
        haskey(references, setting.kind) && continue
        reference = references[setting.kind] = _relaxation_reference(setting, times)
        # The limits must be able to refuse a model whose collisions are 20% too frequent.
        wrong = _relaxation_reference(setting, times; scale = 1.2)
        deviations = _relaxation_deviations(setting, wrong, reference)
        ratio = maximum(d -> d.deviation / d.limit, deviations)
        accepted = Float64(ratio <= 1)
        push!(rows, ("wrong_$(setting.kind)_accepted", ratio, 1.0, "absolute", accepted, 0.0))
    end

    histories = Vector{Any}(undef, length(runs))
    work(k) = runs[k].protons_per_cell * runs[k].cells / runs[k].dt
    Threads.@threads :greedy for k in sort(eachindex(histories); by = work, rev = true)
        histories[k] = _relaxation_history(runs[k], times)
        println("$(keys(runs)[k]) took $(round(histories[k].seconds)) s")
        flush(stdout)
    end
    for (name, setting, (; columns)) in zip(keys(runs), runs, histories)
        reference = references[setting.kind]
        append!(rows, _relaxation_rows(name, setting, columns, reference))
        header = ("time", string.(keys(columns))..., string.("reference_", keys(reference))...)
        table = zip(times, values(columns)..., values(reference)...)
        _write_csv(joinpath(artifact_dir, "$(id)_$name.csv"), header, table)
    end

    artifact = joinpath(artifact_dir, "$(id).csv")
    _write_metric_csv(artifact, rows)
    return _metric_rows_to_results(;
        id,
        category = "collisional_relaxation",
        reference_kind = "independent_kinetic_solution",
        reference = "Landau equation of isotropic ions and equations of the drifts in reference.jl",
        rows,
        artifact,
        notes = "The error is the largest one of all output times. The values belong to the last.",
    )
end

VALIDATION_CASE = ValidationCase(
    id = "47_collisional_relaxation",
    default = false,
    description = "Collisional relaxation of protons, He++ and electrons against kinetic theory.",
    runner = case_47_collisional_relaxation,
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
