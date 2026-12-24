#!/usr/bin/env julia
#
# Case 49: the statistics of the reactions between electrons, ions and neutrals.
#
# Many electrons react in a uniform box without a visible charge. The formulas here and in
# reference.jl give the expected numbers, energies and directions without the simulated model.
using HybridPlasmaPIC, Random, Statistics

if !isdefined(@__MODULE__, :ValidationCase)
    include(joinpath(@__DIR__, "..", "common.jl"))
end
if !isdefined(@__MODULE__, :_ladder_populations)
    include(joinpath(@__DIR__, "reference.jl"))
end

# All limits were fixed before the first run. A single batch has no error of the time step, so its
# means are compared in units of their standard errors. The evolutions have both errors.
const _REACTION_LIMITS = (standard_errors = 4.5, evolution = 0.01)

const _REACTION_SETTING = (
    beam = 2^16, # electrons of each speed in a single batch
    avalanche = (electrons = 2^17, step = 1 / 512, times = (1 / 4, 1 / 2, 1)),
    cooling = (electrons = 2^16, step = 1 / 128, times = (1, 2, 4)),
    equilibrium = (electrons = 2^17, step = 1 / 4, time = 30),
    recombination = (electrons = 2^17, cells = 2^12, step = 1 / 256, times = (1 / 2, 1)),
)

# The box has the length one. Electrons of mass one and as many ions share random places, and each
# species has the weight one. Their charge is too small for a visible field.
function _reaction_species(velocities, seed; ion_mass = 2)
    count, rng = size(velocities, 2), Xoshiro(seed)
    places = rand(rng, count)
    species = map([(-1, 1), (1, ion_mass)]) do (sign, mass)
        ps = ParticleSet{1,Float64}(count; q = sign * 2.0^-60, m = mass)
        ps.x[1] .= places
        ps.weight .= 1 / count
        ps.id .= (sign < 0 ? 0 : count) .+ (1:count)
        ps
    end
    foreach(copyto!, species[1].v, eachrow(velocities))
    return species
end

# Without `options` the electrons ionize nothing.
function _reaction_model(species, seed; cells = 4, options...)
    gas = (neutral_inventory = 0, cross_section = 0, E_iz = 1)
    grid = FourierGrid((cells,), (1.0,))
    st = IonizingElectrostaticPIC(grid, species; rng = Xoshiro(seed), gas..., options...)
    return init!(st, species)
end

# `count` electrons with each of the `speeds` along x.
function _beams(speeds, count)
    velocities = zeros(3, count * length(speeds))
    velocities[1, :] .= repeat(collect(speeds); inner = count)
    return velocities
end

# Calls `report(time)` at each of the `times`.
function _react!(report, st, species, dt, times)
    done = 0
    for time in times
        while done < round(Int, time / dt)
            step!(st, species, dt)
            done += 1
        end
        report(time)
    end
    return nothing
end

function _error_row(name, errors)
    largest = maximum(abs, errors)
    limit = _REACTION_LIMITS.standard_errors
    return (name, largest, 0.0, "standard_errors", largest, limit)
end
function _mean_row(name, values, expected; deviation = std(values))
    measured, limit = mean(values), _REACTION_LIMITS.standard_errors
    error = abs(measured - expected) / (deviation / sqrt(length(values)))
    return (name, measured, expected, "standard_errors", error, limit)
end
_share_row(name, events, share) =
    _mean_row(name, events, share; deviation = sqrt(share * (1 - share)))
_exact_row(name, measured, expected) =
    (name, measured, expected, "absolute", abs(measured - expected), 0.0)
_evolution_row(name, measured, expected; scale = expected, kind = "relative") =
    (name, measured, expected, kind, abs(measured - expected) / scale, _REACTION_LIMITS.evolution)

# Unit vectors without a preferred direction have known means and deviations of their components,
# of the squares and of the products of two components. The row has the largest error of all nine.
function _isotropy_row(name, directions)
    n, (x, y, z) = length(first(directions)), directions
    means = [sum(a) / sqrt(n / 3) for a in (x, y, z)]
    squares = [(sum(abs2, a) - n / 3) / sqrt(4n / 45) for a in (x, y, z)]
    products = [sum(a .* b) / sqrt(n / 15) for (a, b) in ((x, y), (y, z), (z, x))]
    return _error_row(name, [means; squares; products])
end

# The area of a target between and beyond the knots of a table.
const _REACTION_TABLE =
    (energy = (1 / 4, 1.0, 4.0), cross_section = (1 / 2, 1.0, 1 / 4), above_table = :hold)
function _reaction_area(energy)
    energy < 1 / 4 && return 0.0
    energy < 1 && return 1 / 2 + 2 / 3 * (energy - 1 / 4)
    return max(1 / 4, 1 - (energy - 1) / 4)
end

# One batch on neutrals at rest. An electron at speed one has exactly the energy that a reaction
# needs, and does not react. Neutrals with a finite mass of 3 leave 3/4 of the energy for it.
function _threshold_rows(kind, count, seed)
    speeds = (3 / 4, 1.0, 17 / 16, 5 / 4, 3 / 2, 2.0, 3.0)
    share = kind === :finite ? 3 / 4 : 1.0
    recoil = kind === :finite ? (neutral_mass = 3, electron_fraction = 1 / 4) : nothing
    velocities = _beams(speeds, count)
    species = _reaction_species(velocities, seed)
    st = _reaction_model(
        species,
        seed + 1;
        neutral_inventory = 8,
        cross_section = _REACTION_TABLE,
        E_iz = share / 2,
        impact_recoil = recoil,
    )
    step!(st, species, 1 / 16)
    reacted = reshape(species[1].v[1][axes(velocities, 2)] .!= velocities[1, :], count, :)
    return map(enumerate(speeds)) do (k, speed)
        name, events = "threshold_$(kind)_$speed", reacted[:, k]
        speed <= 1 && return _exact_row(name, sum(events), 0)
        depth = 8 * _reaction_area(share * speed^2 / 2) * speed / 16
        _share_row(name, events, -expm1(-depth))
    end
end

# Every electron ionizes a neutral of mass 3 at rest. The energy of 3 that is left in the frame of
# the centre of mass, whose speed is 3/4, goes to two motions with random directions: one quarter
# to that of the electrons against each other, the rest to that of the ion against their middle.
function _recoil_rows(count, seed)
    species = _reaction_species(_beams((3.0,), count), seed)
    st = _reaction_model(
        species,
        seed + 1;
        neutral_inventory = 2,
        cross_section = 2.0^20,
        E_iz = 3 / 8,
        impact_recoil = (neutral_mass = 3, electron_fraction = 1 / 4),
    )
    step!(st, species, 1 / 16)
    electrons, ions = species
    births = nparticles(ions) - count
    births == count || return [_exact_row("recoil_events", births, count)]
    old, new = 1:count, count .+ (1:count)
    primary, secondary = [v[old] for v in electrons.v], [v[new] for v in electrons.v]
    ion = [v[new] for v in ions.v]
    # The reduced masses of the two motions are 1/2 and 1, and their energies 3/4 and 9/4.
    between = (primary .- secondary) ./ sqrt(3)
    apart = ((primary .+ secondary) ./ 2 .- ion) ./ sqrt(9 / 2)
    angle = sum(a .* b for (a, b) in zip(between, apart))
    squares(velocity) = sum(v -> v .^ 2, velocity)
    electron_energy = (9 / 16 + 9 / 8 + 3 / 4) / 2
    return [
        _exact_row("recoil_events", births, count),
        _isotropy_row("recoil_directions_electrons", between),
        _isotropy_row("recoil_directions_ion", apart),
        _mean_row("recoil_independence", angle, 0.0; deviation = 1 / sqrt(3)),
        _mean_row("recoil_energy_primary", squares(primary) ./ 2, electron_energy),
        _mean_row("recoil_energy_secondary", squares(secondary) ./ 2, electron_energy),
        _mean_row("recoil_energy_ion", squares(ion), 9 / 16 + 9 / 8),
    ]
end

# One batch on a warm gas. Its motion lets slow electrons react and selects the targets.
function _warm_rows(count, seed)
    speeds, spread, stock, neutral_mass = (1 / 4, 3 / 4, 1.0, 3 / 2, 3.0), 1 / 2, 8, 3
    velocities = _beams(speeds, count)
    species = _reaction_species(velocities, seed)
    st = _reaction_model(
        species,
        seed + 1;
        neutral_inventory = stock,
        neutral_thermal_energy = 3 / 2 * neutral_mass * stock * spread^2,
        cross_section = 1,
        E_iz = 1 / 2,
    )
    step!(st, species, 1 / 16)
    along, all_beams = species[1].v[1], axes(velocities, 2)
    reacted = along[all_beams] .!= velocities[1, :]
    # The new electrons follow in the order of those that made them. They move like the target.
    targets = zeros(length(all_beams))
    targets[reacted] = along[length(all_beams)+1:end]
    rows = Any[]
    for (k, speed) in enumerate(speeds)
        beam = (k-1)*count+1:k*count
        expected = _warm_reactions(speed, spread, 1 / 2, stock / 16)
        push!(rows, _share_row("warm_events_$speed", reacted[beam], expected.probability))
        push!(rows, _mean_row("warm_targets_$speed", targets[beam], expected.target))
    end
    return rows
end

# One batch of elastic collisions with resting neutrals of mass 4. The frame of the centre of mass
# moves with 2/5, and an electron keeps its speed of 8/5 there.
function _elastic_rows(count, seed)
    species = _reaction_species(_beams((2.0,), count), seed)
    gas = (nσ = 1, mass = 4, velocity = (0.0, 0.0, 0.0), rng = Xoshiro(seed + 2))
    st = _reaction_model(species, seed + 1; elastic_neutral = gas)
    step!(st, species, 1 / 4)
    v = species[1].v
    reacted = v[1] .!= 2
    directions = [(v[c][reacted] .- (c == 1 ? 2 / 5 : 0.0)) ./ (8 / 5) for c = 1:3]
    return [
        _share_row("elastic_events", reacted, -expm1(-1 / 2)),
        _isotropy_row("elastic_directions", directions),
    ]
end

# Electrons lose energy to a cold gas. A collision multiplies the mean of 1/v by 1 + 1/mass and
# happens at a rate proportional to v, so the mean of 1/v grows at a constant rate.
function _cooling_rows((; electrons, step, times), seed)
    species = _reaction_species(_beams((2.0,), electrons), seed)
    gas = (nσ = 1, mass = 4, velocity = (0.0, 0.0, 0.0), rng = Xoshiro(seed + 2))
    st = _reaction_model(species, seed + 1; elastic_neutral = gas)
    rows = Any[]
    _react!(st, species, step, times) do time
        slowness = mean(1 ./ sqrt.(sum(v -> v .^ 2, species[1].v)))
        push!(rows, _evolution_row("cooling_$time", slowness, 1 / 2 + time / 4))
    end
    return rows
end

# Electrons and as many neutrals of mass 4 exchange momentum and energy until both have the same
# velocity and temperature, which follow from the conserved sums. This holds for any step, because
# a collision keeps the relative speed, which alone decides how likely it is.
function _equilibrium_rows((; electrons, step, time), seed)
    species = _reaction_species(_beams((2.0,), electrons), seed)
    gas = (inventory = 1, cross_section = 1, mass = 4, velocity = (0.0, 0.0, 0.0))
    gas = (; gas..., thermal_energy = 3, rng = Xoshiro(seed + 2))
    st = _reaction_model(species, seed + 1; elastic_neutral = gas)
    _react!(Returns(nothing), st, species, step, (time,))
    drift = 2 / (1 + gas.mass)
    temperature = (2^2 / 2 + gas.thermal_energy - (1 + gas.mass) * drift^2 / 2) / 3
    v = species[1].v
    squares = sum(u -> (u .- mean(u)) .^ 2, v)
    shape = mean(abs2, squares) / mean(squares)^2
    scale = sqrt(temperature)
    return [
        _evolution_row("equilibrium_drift", mean(v[1]), drift; scale, kind = "thermal_speed"),
        _evolution_row("equilibrium_temperature", mean(squares) / 3, temperature),
        # The fourth moment of a Maxwellian.
        _evolution_row("equilibrium_shape", shape, 5 / 3),
    ]
end

# Warm electrons of two weights and ions of a third one recombine at the constant rate one, so the
# density n obeys dn/dt = -n².
function _recombination_rows((; electrons, cells, step, times), seed)
    rng = Xoshiro(seed + 3)
    species = _reaction_species(randn(rng, 3, electrons), seed)
    foreach(v -> randn!(rng, v), species[2].v)
    species[1].weight[1:2:end] .*= 1 / 2
    species[1].weight[2:2:end] .*= 3 / 2
    recombination = (rate = 1, policy = :unequal_weight, rng = Xoshiro(seed + 2))
    st = _reaction_model(species, seed + 1; cells, recombination)
    rows = Any[]
    _react!(st, species, step, times) do time
        density = sum(species[1].weight)
        push!(rows, _evolution_row("recombination_$time", density, 1 / (1 + time)))
    end
    charge = sum(big, species[1].weight) - sum(big, species[2].weight)
    push!(rows, _exact_row("recombination_charge", Float64(charge), 0))
    push!(rows, _exact_row("recombination_ids", _repeated(species), 0))
    return rows
end
# How many identifiers occur more than once.
_repeated(species) = sum(nparticles, species) - length(union(species[1].id, species[2].id))

# Each electron can ionize four times. The gas has three neutrals for each of them.
function _avalanche_rows((; electrons, step, times), seed)
    speed, stock = 3.0, 3
    species = _reaction_species(_beams((speed,), electrons), seed)
    st = _reaction_model(species, seed + 1; neutral_inventory = stock, cross_section = 1, E_iz = 1)
    expected = _ladder_populations(speed^2 / 2, 1, 1, stock, times)
    rows, column = Any[], 0
    remaining() = Float64(electrostatic_diagnostics(st, species).neutral_remaining)
    _react!(st, species, step, times) do time
        column += 1
        energies = sum(v -> v[1:electrons] .^ 2, species[1].v) ./ 2
        levels = round.(Int, speed^2 / 2 .- energies)
        for level = 0:4
            share = count(==(level), levels) / electrons
            name = "avalanche_$(time)_level_$level"
            options = (scale = 1, kind = "absolute")
            push!(rows, _evolution_row(name, share, expected[level+1, column]; options...))
        end
        push!(rows, _evolution_row("avalanche_$(time)_stock", remaining(), expected[end, column]))
    end
    births = nparticles(species[1]) - electrons
    push!(rows, _exact_row("avalanche_neutrals", remaining(), stock - births / electrons))
    push!(rows, _exact_row("avalanche_ions", nparticles(species[2]) - electrons, births))
    push!(rows, _exact_row("avalanche_ids", _repeated(species), 0))
    return rows
end

function case_49_reaction_statistics(artifact_dir::AbstractString; setting = _REACTION_SETTING)
    id = "49_reaction_statistics"
    mkpath(artifact_dir)
    # The longest ones come first. The seeds of all parts differ.
    parts = (
        seed -> _recombination_rows(setting.recombination, seed),
        seed -> _avalanche_rows(setting.avalanche, seed),
        seed -> _equilibrium_rows(setting.equilibrium, seed),
        seed -> _cooling_rows(setting.cooling, seed),
        seed -> _threshold_rows(:massive, setting.beam, seed),
        seed -> _threshold_rows(:finite, setting.beam, seed),
        seed -> _warm_rows(setting.beam, seed),
        seed -> _recoil_rows(setting.beam, seed),
        seed -> _elastic_rows(setting.beam, seed),
    )
    results = Vector{Any}(undef, length(parts))
    Threads.@threads :greedy for k in eachindex(results)
        started = time()
        results[k] = parts[k](10k)
        println("part $k took $(round(time() - started; digits = 1)) s")
    end
    rows = reduce(vcat, results)
    artifact = joinpath(artifact_dir, "$id.csv")
    _write_metric_csv(artifact, rows)
    return _metric_rows_to_results(;
        id,
        category = "reaction_statistics",
        reference_kind = "independent_rate_equations",
        reference = "Rate equations, kinematics and conservation laws",
        rows,
        artifact,
        notes = "Single batches are compared in units of their standard errors.",
    )
end

VALIDATION_CASE = ValidationCase(
    id = "49_reaction_statistics",
    default = false,
    description = "Statistics of ionization, elastic scattering and recombination.",
    runner = case_49_reaction_statistics,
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
