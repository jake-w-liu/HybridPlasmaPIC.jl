# Electrons that ionize a neutral stock. The reference moves the particles with the electrostatic
# model, repeats the random choices and applies the law of one collision to each new pair.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
include("support/ionizing.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const TARGET = (0.25, -0.125, 0.5)
const STREAMS = ((fraction = 1, velocity = TARGET), (fraction = 3, velocity = (0.0, 0.5, 0.0)))
const AREAS = table((0.2, 0.3, 0.9), (0.25, 1.0, 0.5))
# The straight lines between the knots of `AREAS`.
area(e) = e < 0.2 ? 0 : e < 0.3 ? 0.25 + 7.5 * (e - 0.2) : e < 0.9 ? 1 - (e - 0.3) / 1.2 : 0.5
const CASES = (
    resting = ((; cross_section = 1.5), [(0, 0, 0)], [1], e -> 1.5),
    moving = ((; cross_section = AREAS, neutral_velocity = TARGET), [TARGET], [1], area),
    streams = (
        (; cross_section = 1.5, neutral_streams = STREAMS),
        getfield.(STREAMS, :velocity),
        [1 / 4, 3 / 4],
        e -> 1.5,
    ),
    bounded = (
        (; cross_section = table((0, 0.5), (1, 2), :zero), neutral_streams = STREAMS),
        getfield.(STREAMS, :velocity),
        [1 / 4, 3 / 4],
        e -> e <= 0.5 ? 1 + 2e : 0,
    ),
)

@testset "Electrons ionize by the density, the area and the relative speed, $name" for name in
                                                                                       keys(CASES)
    for T in (name === :resting ? (Float32, Float64) : (Float64,))
        g, dt = FourierGrid((4,), (T(0.5),)), T(1 / 64)
        shape = name === :streams ? TSC() : CIC()
        options, velocities, shares, law = CASES[name]
        species = plasma(g, 40)
        st = ionizing(g, species; neutral_inventory = 20, E_iz = 1 / 16, shape, options...)
        before = moved(g, species, dt; shape)
        function rates(p)
            v = velocity(before[1], p)
            return map(velocities, shares) do u, share
                energy = Float64(sum(abs2, v .- Q.(u)) / 4)
                return energy > 1 / 16 ? 20 * share / 0.5 * law(energy) * 2sqrt(energy) : 0.0
            end
        end
        events = [(p, velocities[j]) for (p, j) in chosen(Xoshiro(3), 40, dt, rates)]
        init!(st, species)
        arrays = map(ps -> ps.x[1], species)
        @test step!(st, species, dt) === st
        @test all(species[s].x[1] === arrays[s] for s = 1:2)
        @test 5 <= length(events) <= 35
        r = check_batch(st, species, before, events, dt)
        d = electrostatic_diagnostics(st, species)
        @test (d.time, d.step, d.nextid) == (dt, 1, 81 + 2length(events))
        @test d.neutral_remaining == 20 - r.neutral && d.total_ionization == r
        name === :resting && continue
        # The electrons lose in the laboratory what they lose to the target and its motion.
        weight(u) = sum(Q(species[1].weight[p]) for (p, target) in events if target == u)
        used = map(weight, velocities)
        momentum = [sum(Q(7 // 2) .* used .* Q.(getindex.(velocities, c))) for c = 1:3]
        energy = sum(Q(7 // 4) .* used .* map(u -> sum(abs2, Q.(u)), velocities))
        lost = kinetic(before[1]) - kinetic(species[1], 1:40)
        if name === :moving
            stock = d.neutral_motion
            debit = stock.last.neutral_bulk_debit
        else
            stock = d.neutral_stream_stock
            debit = stock.last.neutral_debit
            @test collect(stock.last.debited_weight) == used
            @test collect(stock.remaining_weight) == 20 .* Q.(shares) .- used
            relative = (Q.(velocities[1]) .- Q.(velocities[2]))
            (a, b) = stock.remaining_weight
            @test stock.velocity_spread_energy == Q(7 // 4) * a * b / (a + b) * sum(abs2, relative)
        end
        @test stock.last.primary_lab_loss == lost == r.kinetic_loss + stock.last.bath_work
        @test (debit.mass, debit.energy) == (Q(7 // 2) * r.neutral, energy)
        @test collect(debit.momentum) == momentum
        @test stock.total == stock.last
    end
end

@testset "Only an energy above the binding energy ionizes" begin
    # The energy in the frame of the target is 1/4 before the step.
    for (E_iz, events) in ((1 / 4, 0), (prevfloat(1 / 4), 2), (0, 2))
        species = plasma(LINE, 2; speed = 1.25, spread = 0)
        for ps in species
            ps.v[1] .= 1.25
        end
        options = (; neutral_velocity = (0.25, 0.0, 0.0), cross_section = CERTAIN, E_iz)
        st = init!(ionizing(LINE, species; neutral_inventory = 8, options...), species)
        step!(st, species, 1 / 64)
        r = electrostatic_diagnostics(st, species).last_ionization
        @test r.events == events
        events == 0 && continue
        # The electrons keep almost nothing or all of their relative speed.
        kept = E_iz == 0 ? 1.0 : sqrt(1 - 4 * prevfloat(1 / 4))
        @test species[1].v[1][1:2] ≈ [0.25 + kept, 0.25 + kept] rtol = 4eps()
    end
end

@testset "Without collisions the particles follow the electrostatic model" begin
    empty = plasma(LINE, 0)
    for (species, options) in (
        (plasma(LINE, 9), (; cross_section = 0, neutral_inventory = 5)),
        (plasma(LINE, 9), (; cross_section = 1, neutral_inventory = 0)),
        (empty, (; cross_section = floatmax(), neutral_inventory = 2)),
    )
        rng, ps = Xoshiro(3), deepcopy(species)
        st = init!(ionizing(LINE, species; E_iz = 0, rng, options...), species)
        es = init_espic!(ElectrostaticPIC(LINE, ps), ps)
        for dt in (0.02, 0.05, 0)
            step!(st, species, dt)
            step_espic!(es, ps, dt)
        end
        @test contents(species) == contents(ps)
        @test st.inner.E == es.E && st.rng == rng
        d = electrostatic_diagnostics(st, species)
        @test (d.time, d.step, d.total_ionization.events) == (0.02 + 0.05, 2, 0)
        @test d.neutral_remaining == options.neutral_inventory
    end
end

@testset "Elastic collisions precede ionization, $kind" for kind in (:prescribed, :recoiling)
    dt, species = 1 / 32, plasma(LINE, 40)
    drift, thermal = (0.5, 0.25, -0.125), kind === :recoiling ? 0.25 : 0.0
    # The mass of the recoiling gas is 8 and its density times the area is 16.
    source =
        kind === :prescribed ? (; nσ = 16) :
        (; inventory = 2, cross_section = 4, thermal_energy = 3 / 2 * 8 * thermal^2)
    options = (; cross_section = 1.5, neutral_inventory = 20, E_iz = 1 / 16)
    elastic_neutral = (; source..., mass = 4, velocity = drift, rng = Xoshiro(8))
    st = init!(ionizing(LINE, species; options..., elastic_neutral), species)
    before = moved(LINE, species, dt)
    entered = deepcopy(before[1])
    gas = (; nσ = 16, T_n = 4 * thermal^2, m_n = 4, u_n = drift)
    collide_neutral_mcc!(before[1], dt; gas..., rng = Xoshiro(8))
    function rates(p)
        speed = sqrt(Float64(sum(abs2, velocity(before[1], p))))
        return [speed^2 / 4 > 1 / 16 ? 20 / 0.5 * 1.5 * speed : 0.0]
    end
    events = [(p, (0, 0, 0)) for (p, _) in chosen(Xoshiro(3), 40, dt, rates)]
    step!(st, species, dt)
    @test check_batch(st, species, before, events, dt).events > 0
    d = electrostatic_diagnostics(st, species).neutral_elastic
    gain = kinetic(entered) - kinetic(before[1])
    push = sum(1:40) do p
        Q(entered.weight[p]) / 2 .* (velocity(entered, p) .- velocity(before[1], p))
    end
    @test d.last.bath_energy == -d.last.electron_kinetic_change == gain
    @test collect(d.last.bath_momentum) == push && !iszero(push)
    work = sum(Q.(drift) .* push)
    if kind === :prescribed
        @test (d.last.drift_work, d.last.bath_frame_energy) == (work, gain - work)
        @test d.total == d.last
        continue
    end
    # The gas keeps its mass and takes the whole momentum and energy.
    (; reservoir) = d
    momentum = 8 .* Q.(drift) .+ push
    bulk = sum(abs2, momentum) / 16
    @test (reservoir.mass, collect(reservoir.momentum)) == (8, momentum)
    @test reservoir.energy == 3 // 4 + 4 * sum(abs2, Q.(drift)) + gain
    @test reservoir.thermal_energy == reservoir.energy - bulk
    @test collect(reservoir.bulk_velocity) ≈ momentum ./ 8 rtol = 2eps()
    @test reservoir.thermal_speed ≈ sqrt(reservoir.thermal_energy / 12) rtol = 2eps()
    @test reservoir.temperature_energy == reservoir.thermal_energy / 3
    @test d.last.bath_bulk_change == bulk - 4 * sum(abs2, Q.(drift))
    @test d.last.bath_thermal_change == gain - d.last.bath_bulk_change
end

@testset "A refused step changes nothing" begin
    options = (; cross_section = CERTAIN, E_iz = 1 / 16)
    function start(; neutral_inventory = 100, more...)
        species = plasma(LINE, 8)
        st = ionizing(LINE, species; options..., neutral_inventory, more...)
        return init!(st, species), species
    end
    # The last electron needs more than the rest of the stock.
    st, species = start(; neutral_inventory = 5)
    check_rejected("remaining neutral inventory", st, species) do
        step!(st, species, 1 / 64)
    end
    streams = map(row -> merge(row, (; fraction = 1)), STREAMS)
    st, species = start(; neutral_inventory = 10.5, neutral_streams = streams)
    check_rejected("target stream inventory", st, species) do
        step!(st, species, 1 / 64)
    end
    gas = (; inventory = 1e-3, cross_section = 1e6, thermal_energy = 0, mass = 1e-3)
    st, species = start(; elastic_neutral = (; gas..., velocity = (0, 0, 0), rng = Xoshiro(8)))
    check_rejected("exceeds the neutral reservoir", st, species) do
        step!(st, species, 1 / 64)
    end
end
