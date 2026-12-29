# Electrons that ionize a neutral stock. The reference moves the particles with the electrostatic
# model, repeats the random choices and applies the law of one collision to each new pair.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
include("support/ionizing.jl")
include("../models/support/saved_states.jl")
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

@testset "Reordering a dense neutral cloud cannot supply ionization energy" begin
    # Each species has the same weights at x = 0. Each small weight is
    # half a spacing above the large one, so each addition rounds down.
    # A resting pair one cell away would feel a spurious electric field.
    n = 16384
    e, i = ps = [ParticleSet{1,Float32}(n + 2; q, m = 1) for q in (-1, 1)]
    i.id .+= n + 2
    e.weight[1] = i.weight[n+1] = 2^24
    e.x[1][end] = i.x[1][end] = 1
    grid = FourierGrid((3,), (3.0f0,))
    gas = (; neutral_inventory = 4, cross_section = 64, E_iz = 0.25, rng = Xoshiro(77))
    st = init!(IonizingElectrostaticPIC(grid, ps; gas...), ps)
    @test all(iszero, st.inner.E)
    step!(st, ps, 1 / 32)
    report = electrostatic_diagnostics(st, ps)
    @test iszero(report.last_ionization.events)
    @test report.neutral_remaining == 4
    @test e.v[1][end] == i.v[1][end] == 0
end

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
                e = Float64(sum(abs2, v .- Q.(u)) / 4)
                return e > 1 / 16 ? 20 * share / 0.5 * law(e) * 2sqrt(e) : 0.0
            end
        end
        events = [(p, velocities[j]) for (p, j) in chosen(Xoshiro(3), 40, dt, rates)]
        init!(st, species)
        arrays = map(ps -> ps.x[1], species)
        step!(st, species, dt)
        @test all(species[s].x[1] === arrays[s] for s = 1:2)
        @test 5 <= length(events) <= 35
        r = check_batch(st, species, before, events, dt)
        d = electrostatic_diagnostics(st, species)
        @test (d.time, d.step, d.nextid) == (dt, 1, 81 + 2length(events))
        @test d.neutral_remaining == 20 - r.neutral && d.total_ionization == r
        name === :resting && continue
        # The electrons lose in the laboratory what they lose to the target and its motion.
        weight(u) = sum(Q(species[1].weight[p]) for (p, target) in events if target == u)
        used = collect(map(weight, velocities))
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

@testset "A selected cold stream must have a reachable draw" begin
    # Both streams have speed one relative to every primary. A zero second
    # draw reaches the smaller stream first. Move it to the last position
    # without changing any velocity, debit or work.
    function source(T, m, reversed, cross_section, count)
        g = FourierGrid((4,), (one(T),))
        gas = ((fraction = 1, velocity = (0, 1, 0)), (fraction = m, velocity = (0, -1, 0)))
        return started(
            g,
            together(g, spread(count); weight = 1 / 4, speed = 0);
            neutral_inventory = T(2)^precision(T),
            cross_section,
            E_iz = count == 1 ? 1 / 8 : 0,
            neutral_streams = reversed ? reverse(gas) : gas,
            rng = Xoshiro(0, 1, 0, 1),
        )
    end
    for T in (Float32, Float64), count in (1, 2)
        grid = T(2)^precision(T)
        law = count == 1 ? 1 : table((0, 1), (1, 1))
        for m in (grid, grid - one(T))
            run = source(T, m, false, law, count)
            step!(run..., T(1 / 16))
            saved = H._checkpoint_state(run...)
            @test length(saved.birth_targets) == count && first(saved.birth_targets) == 1
            target = source(T, m, true, law, count)
            candidate = merge(
                saved,
                (
                    neutral_streams = reverse(saved.neutral_streams),
                    birth_targets = 3 .- saved.birth_targets,
                ),
            )
            # When m = grid - 1 the lower endpoint is the last scalar draw.
            @test (Q(prevfloat(one(T))) * (Q(m) + 1) >= m) == (m < grid)
            if m == grid
                check_rejected(
                    () -> H._restore_checkpoint_state!(target..., candidate),
                    "matching ordered primary",
                    target...,
                )
            else
                H._restore_checkpoint_state!(target..., candidate)
                @test first(H._checkpoint_state(target...).birth_targets) == 2
            end
        end
    end
end

@testset "Each of several cold births needs a positive probability" begin
    for T in (Float32, Float64), moving in (false, true)
        g = FourierGrid((4,), (one(T),))
        drift = (zero(T), T(moving), zero(T))
        function run(stock, speed, section)
            ps = together(g, spread(2); speed = 0, weight = 1 / 4)
            ps[1].v[2] .= T(speed) + drift[2]
            rng = Xoshiro(0, 0, 1, 0)
            model = started(
                g,
                ps;
                neutral_inventory = stock,
                cross_section = section,
                E_iz = 0,
                neutral_velocity = drift,
                rng,
            )
            step!(model..., 1)
            return model
        end
        # Zero binding preserves both incident velocities. A transverse
        # edit leaves the charge, positions and work unchanged.
        message = "matching ordered primary"
        law = table((0, 1 / 2, 1), (64, 64, 0), :zero)
        for section in (64, law)
            model = run(1, 1, section)
            @test model[1].last.events == 2
            H._restore_checkpoint_state!(model..., H._checkpoint_state(model...))
            edit(speed) = put(drift[2] + T(speed), :inner, :species, 1, :v, 2, 2)
            check_damage(model, message => edit(0))
            section === law && check_damage(model, message => edit(2))
        end

        # The first two draws are zero. In minimum subnormal units, the
        # untagged older rate gives 5/8 instead of 15/32, the new one
        # gives 35/64 instead of 7/16, and neither admits speed 3/8.
        tiny = nextfloat(zero(T))
        old = run(1, 5 / 8, tiny)
        legacy = merge(H._checkpoint_state(old...), (initial_neutral = Q(3 // 4),))
        fresh = run(3 / 4, 5 / 8, tiny)
        @test (legacy.last.events, fresh[1].last.events) == (2, 0)
        H._restore_checkpoint_state!(fresh..., legacy)
        recent = run(5 / 4, 7 / 16, tiny)
        @test recent[1].last.events == 2
        H._restore_checkpoint_state!(recent..., H._checkpoint_state(recent...))
        for model in (fresh, recent)
            change = put(drift[2] + T(3 / 8), :inner, :species, 1, :v, 2, 2)
            check_damage(model, message => change)
        end
    end
end

@testset "Zero total loss fixes every primary velocity" begin
    for T in (Float32, Float64)
        g = FourierGrid((4,), (one(T),))
        ps = together(g, spread(2); speed = 0)
        ps[1].v[2] .= T(2)^32
        model = started(g, ps; neutral_inventory = 8, cross_section = 64, E_iz = 12)
        step!(model..., 1)
        @test model[1].last.events == 2 && iszero(model[1].last.kinetic_loss)
        H._restore_checkpoint_state!(model..., H._checkpoint_state(model...))
        # A resting electron cannot ionize. At speed 5 the electron must
        # cool to speed 1, contradicting an exactly zero total loss.
        edit(v) = put(T(v), :inner, :species, 1, :v, 2, 2)
        message = "matching ordered primary"
        check_damage(model, message => edit(0), message => edit(5))
    end
end

@testset "Cold births must admit the incident momentum and energy" begin
    for T in (Float32, Float64), kind in (:stationary, :moving, :streams)
        g = FourierGrid((4,), (one(T),))
        u = kind === :stationary ? zero(T) : T(1 / 4)
        drift = (zero(T), u, zero(T))
        streams = (
            (fraction = 1, velocity = drift),
            (fraction = 1, velocity = (zero(T), u + T(5 / 8), zero(T))),
        )
        gas = kind === :streams ? (; neutral_streams = streams) : (; neutral_velocity = drift)
        # The last electron is below both thresholds at another site.
        ps = together(g, spread(3); speed = 0)
        ps[1].v[2] .= u .+ T[5/8, 5/8, 5/16]
        run = started(g, ps; neutral_inventory = 8, cross_section = 64, E_iz = 1 / 8, gas...)
        step!(run..., 1 / 16)
        @test ps[1].v[2][1:2] == fill(u + T(3 / 8), 2)
        last = run[1].last
        @test (last.events, last.kinetic_loss, last.recoil) == (2, 1 // 4, (0, 1 // 2, 0))
        H._restore_checkpoint_state!(run..., H._checkpoint_state(run...))
        # A change from 3/8 to 1/2 in the target frame gives negative
        # incident velocity variance. An equal transverse shift keeps
        # it zero, but cooling the inferred beam must shrink that shift.
        change = put(u + T(1 / 2), :inner, :species, 1, :v, 2, 2)
        shift = put(v -> [fill(T(1 / 4), 2); v[3:end]], :inner, :species, 1, :v, 3)
        check_damage(
            run,
            "incident primary momentum" => change,
            "matching ordered primary" => shift,
        )
        # All three edits allow positive incident variance. Reversal
        # contradicts the recoil sign. Opposite transverse shifts spend
        # all the loss along y, leaving no change in z despite cooling.
        # Raising y as well requires more than the saved energy.
        flip = put(v -> [fill(u - T(3 / 8), 2); v[3:end]], :inner, :species, 1, :v, 2)
        cross = put(v -> [T(1 / 2); T(-1 / 2); v[3:end]], :inner, :species, 1, :v, 3)
        increase = put(v -> [fill(u + T(1 / 2), 2); v[3:end]], :inner, :species, 1, :v, 2)
        check_damage(
            run,
            "primary recoil points" => flip,
            "matching ordered primary" => cross,
            "primary recoil requires" => increase ∘ cross,
        )
        if kind === :stationary
            # Equality also requires the common velocity to exist at
            # particle precision. Move it a fraction of one spacing.
            function between(record)
                v = Q(5 // 8) + Q(eps(T))^2
                recoil = (Q(0), 2 * (v - 3 // 8), Q(0))
                receipt = merge(record.last, (; recoil, kinetic_loss = v^2 - Q(3 // 8)^2))
                return merge(record, (last = receipt, total = receipt))
            end
            check_damage(run, "incident primary velocity" => between)
        end
    end

    # Three identical sites can contain an unreacted member of the
    # incident beam. A probability between the two highest draws
    # gives two births, and the unchanged candidate may be skipped.
    rng = Xoshiro(3)
    draws = sort([rand(rng) for _ = 1:3])
    rate = -log1p(-(draws[2] + draws[3]) / 2) / 5
    ps = together(UNIT, fill((1 / 8,), 3); speed = 0)
    ps[1].v[2] .= 5 / 8
    run = started(UNIT, ps; neutral_inventory = 8, cross_section = rate, E_iz = 1 / 8)
    step!(run..., 1)
    @test run[1].last.events == 2
    H._restore_checkpoint_state!(run..., H._checkpoint_state(run...))
    @test sort(ps[1].v[2][1:3]) == [3 / 8, 3 / 8, 5 / 8]

    # A common change can be valid even when the incoming velocities
    # differ. The area table selects only the stream comoving in z.
    ps = together(UNIT, spread(2); speed = 0)
    ps[1].v[2] .= 5 / 8
    ps[1].v[3] .= (-1 / 8, 1 / 8)
    streams = Tuple((fraction = 1, velocity = (0, 0, w)) for w in ps[1].v[3])
    law = table((0, 1 / 5), (64, 64), :zero)
    run = started(
        UNIT,
        ps;
        neutral_inventory = 8,
        neutral_streams = streams,
        cross_section = law,
        E_iz = 1 / 8,
    )
    step!(run..., 1 / 16)
    @test run[1].last.recoil == (0, 1 // 2, 0)
    H._restore_checkpoint_state!(run..., H._checkpoint_state(run...))
    @test ps[1].v[3][1:2] == [-1 / 8, 1 / 8]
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
    # A target of mass 5 that recoils leaves 15/4 of the energy of an electron at speed 3.
    impact_recoil = (neutral_mass = 5, electron_fraction = 1 / 4)
    options = (; cross_section = CERTAIN, impact_recoil, neutral_inventory = 8)
    for (E_iz, events) in ((15 / 4, 0), (prevfloat(15 / 4), 2))
        run = started(UNIT, together(UNIT, spread(2); speed = 3); options..., E_iz)
        step!(run..., 1 / 16)
        @test electrostatic_diagnostics(run...).last_ionization.events == events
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

@testset "A subnormal density times area can give an ordinary optical depth" begin
    for T in (Float32, Float64)
        g = FourierGrid((2,), (one(T),))
        area, speed, dt = nextfloat(zero(T)), inv(2eps(T)), inv(floatmin(T))
        # The depth is inventory/2. Rounding the rate first gives 1/2 or 1
        # instead. Each seed places its draw between the two probabilities.
        for (inventory, seed, scatter) in ((T(11 / 8), 8, 3), (T(13 / 8), 11, 1))
            probability = -expm1(-inventory / 2)
            rounded = -expm1(-(inventory * area) * speed * dt)
            for channel in (:stationary, :moving, :impact, :elastic)
                elastic = channel === :elastic
                rng = Xoshiro(elastic ? scatter : seed)
                source = copy(rng)
                elastic && ntuple(_ -> randn(rng, T), 3)
                draw = rand(rng, T)
                @test min(probability, rounded) < draw < max(probability, rounded)
                hit = draw < probability
                if hit
                    elastic ? ntuple(_ -> rand(rng, T), 2) : ntuple(_ -> randn(rng, T), 6)
                end
                ps = together(g, [(T(1 / 4),)]; speed = 0, weight = 1 / 8)
                drift = (zero(T), channel === :moving ? -one(T) : zero(T), zero(T))
                ps[1].v[2][1] = speed + drift[2]
                options = if elastic
                    gas = (;
                        inventory,
                        cross_section = area,
                        mass = 4,
                        velocity = drift,
                        thermal_energy = 0,
                        rng = source,
                    )
                    (;
                        neutral_inventory = 0,
                        cross_section = 0,
                        elastic_neutral = gas,
                        rng = Xoshiro(945),
                    )
                else
                    recoil =
                        channel === :impact ? (neutral_mass = 5, electron_fraction = 0.5) : nothing
                    (;
                        neutral_inventory = inventory,
                        cross_section = area,
                        neutral_velocity = drift,
                        impact_recoil = recoil,
                        rng = source,
                    )
                end
                st, _ = started(g, ps; E_iz = 1, options...)
                step!(st, ps, dt)
                @test (elastic ? ps[1].v[2][1] != speed : st.last.events == 1) == hit
                @test (elastic ? st.elastic.rng : st.rng) == rng
                record = H._checkpoint_state(st, ps)
                H._validate_checkpoint_state(record, st)
                if channel === :impact
                    legacy = (; record..., source_policy = :finite_mass_jacobi_impact_post_drift)
                    @test_throws "selected primaries differ" H._validate_checkpoint_state(
                        legacy,
                        st,
                    )
                end
            end
        end
    end
end

@testset "A shared elastic drift distinguishes a comoving ionization target" begin
    # Two unequal masses share the y velocity 7/8. The elastic draw
    # gives a half turn and radius one about (8, 7/8, 0).
    for T in (Float32, Float64)
        stream = Xoshiro(UInt64(1) << 56, 0, 0, 0)
        gas = (; nσ = 64, mass = 2, velocity = (8, 7 / 8, -1 / 2), rng = copy(stream))
        ntuple(_ -> randn(stream, T), 3)
        rand(stream, T)
        z = 2big(rand(stream, T)) - 1
        @test rand(stream, T) == 1 / 2
        velocity = T.((8 - sqrt(1 - z^2), 7 / 8, z))
        for shift in (-1, 0, 1)
            g = FourierGrid((4,), (one(T),))
            ps = together(g, spread(1); speed = 8)
            ps[1].v[2][1] = T(7 / 8)
            ps[1].v[3][1] = 1
            target = Base.setindex(velocity, nextfloat(velocity[2], shift), 2)
            run = started(
                g,
                ps;
                neutral_inventory = 4,
                cross_section = 128 / eps(T),
                E_iz = 0,
                neutral_velocity = target,
                elastic_neutral = gas,
                rng = Xoshiro(612),
            )
            step!(run..., one(T))
            st = first(run)
            @test map(first, ps[1].v) == velocity
            @test st.last.events == !iszero(shift)
            @test st.nextid == (iszero(shift) ? 3 : 5)
            @test (st.rng == Xoshiro(612)) == iszero(shift)
            @test st.elastic.rng == stream
            H._validate_checkpoint_state(H._checkpoint_state(run...), st)
        end
    end
end

@testset "An almost polar elastic collision leaves the primary below threshold" begin
    mass = 0.1742815289792201
    rate = inv(floatmin(Float64))
    tiny = nextfloat(0.0)
    for (u, dt, binding) in ((32768tiny, 64 / eps(), 0.0), (1.0, 1.0, 1.2332680465078064e-10))
        rng = Xoshiro(24, 24, 24, 0)
        gas = (; nσ = rate, mass, velocity = (0.0, 0.0, u), rng = copy(rng))
        ntuple(_ -> randn(rng, Float64), 3)
        rand(rng)
        cosine = 2big(rand(rng)) - 1
        sine, cosine_phi = sincospi(2big(rand(rng)))
        radial = sqrt(1 - cosine^2)
        factor = big(u) * mass / (1 + big(mass))
        expected = Float64.(factor .* (radial * cosine_phi, radial * sine, 1 + cosine))
        @test sum(x -> Q(x)^2, expected) / 2 <= Q(binding)

        g = FourierGrid((2,), (1.0,))
        ps = together(g, [(1 / 4,)]; speed = 0)
        st, _ = started(
            g,
            ps;
            neutral_inventory = 1,
            cross_section = rate,
            E_iz = binding,
            elastic_neutral = gas,
            rng = Xoshiro(888),
        )
        step!(st, ps, dt)
        @test iszero(st.last.events) && st.nextid == 3
        @test st.rng == Xoshiro(888) && st.elastic.rng == rng
        measured = map(first, ps[1].v)
        @test maximum(abs, measured .- expected) <= 64eps() * maximum(abs, expected)
        H._validate_checkpoint_state(H._checkpoint_state(st, ps), st)
    end
end

@testset "An oblique elastic encounter can leave a slow primary" begin
    for T in (Float32, Float64), seed in (T === Float32 ? 17 : 1, 2)
        # Choose the represented gas velocity nearest the opposite of the
        # outgoing unit vector. Equal masses leave a small nonzero residual.
        rng = Xoshiro(seed)
        ntuple(_ -> randn(rng, T), 3)
        rand(rng, T)
        cosine = 2big(rand(rng, T)) - 1
        sine, cosine_phi = sincospi(2big(rand(rng, T)))
        radial = sqrt(1 - cosine^2)
        direction = (radial * cosine_phi, radial * sine, cosine)
        velocity = map(x -> T(-x), direction)
        speed = sqrt(sum(abs2, big.(velocity)))
        expected = T.((big.(velocity) .+ speed .* direction) ./ 2)
        energy = sum(x -> Q(x)^2, expected) / 2
        binding = eps(T)^2 / (seed == 2 ? 16 : 2^20)
        @test (energy > Q(binding)) == (seed != 2)

        g = FourierGrid((2,), (one(T),))
        ps = together(g, [(T(1 / 4),)]; speed = 0)
        gas = (; nσ = 64, mass = 1, velocity, rng = Xoshiro(seed))
        run = started(
            g,
            ps;
            neutral_inventory = 1,
            cross_section = 2^18 / eps(T),
            E_iz = binding,
            elastic_neutral = gas,
        )
        step!(run..., 1)
        st = first(run)
        @test st.elastic.rng == rng
        @test st.elastic.last.bath_energy == -energy
        @test st.elastic.last.bath_momentum == map(x -> -Q(x), expected)
        @test (st.last.events, st.nextid) == (seed == 2 ? (0, 3) : (1, 5))
        H._validate_checkpoint_state(H._checkpoint_state(run...), st)
    end
end

@testset "A moving target can match just two components after elastic scattering" begin
    for (T, seed) in ((Float32, 25), (Float64, 4))
        rng = Xoshiro(seed)
        ntuple(_ -> randn(rng, T), 3)
        rand(rng, T)
        # The relative velocity points along +z. For m_n = 1 and m_e = -cosχ
        # the outgoing z velocity is exactly the partner's, at any incident speed.
        mass = one(T) - 2rand(rng, T)
        @test mass > 0
        sine, cosine = sincospi(2big(rand(rng, T)))
        speed = ldexp(one(T), precision(T) + 5)
        transverse = (big(speed) - 1) * sqrt((1 - big(mass)) / (1 + big(mass)))
        x, y = T(transverse * cosine), T(transverse * sine)
        for z in (zero(T), one(T))
            g = FourierGrid((2,), (one(T),))
            ps = together(g, [(T(1 / 4),)]; speed = 0)
            ps[1].m = mass
            ps[1].v[3][1] = speed
            gas = (; nσ = 1, mass = 1, velocity = (0, 0, 1), rng = Xoshiro(seed))
            st, _ = started(
                g,
                ps;
                neutral_inventory = 1,
                cross_section = 128,
                E_iz = mass / 4,
                neutral_velocity = (x, y, z),
                elastic_neutral = gas,
            )
            step!(st, ps, 1)
            @test st.elastic.rng == rng
            @test st.elastic.last.bath_momentum[3] == Q(mass) * (Q(speed) - 1)
            @test (st.last.events, st.nextid) == (iszero(z) ? (1, 5) : (0, 3))
            H._validate_checkpoint_state(H._checkpoint_state(st, ps), st)
        end
    end
end

@testset "Elastic depth uses the difference of both stored velocities" begin
    for T in (Float32, Float64)
        g = FourierGrid((2,), (one(T),))
        q = nextfloat(zero(T))
        for (v, u, h) in ((1 / 2, -eps(T) / 8, 1), (5 / 8, eps(T) / 4, 4 / 5)),
            law in ((; nσ = 16q), (; inventory = 16, cross_section = q, thermal_energy = 0))

            # A zero draw reacts only above half a unit. Rounding the
            # difference to v before multiplying loses the correction u.
            hit = (Q(T(v)) - Q(u)) * Q(T(h)) > 1 // 2
            velocity = (zero(T), u / 16, zero(T))
            gas = (; law..., mass = 1, velocity, rng = Xoshiro(1, 0, 1, 0))
            ps = together(g, [(T(1 / 4),)]; speed = 0)
            ps[1].v[2][1] = T(v) / 16
            run = started(
                g,
                ps;
                neutral_inventory = 0,
                cross_section = 0,
                E_iz = 0,
                elastic_neutral = gas,
            )
            step!(run..., T(h))
            @test (only(ps[1].v[2]) != T(v) / 16) == hit
            saved = H._checkpoint_state(run...)
            if hit && haskey(law, :nσ)
                @test saved.source_policy ===
                      :elastic_exact_relative_depth_then_ionization_post_drift
                legacy = merge(
                    saved,
                    (; source_policy = :elastic_exact_subnormal_depth_then_ionization_post_drift),
                )
                @test_throws "possible collision" H._validate_checkpoint_state(legacy, first(run))
            end
            H._restore_checkpoint_state!(run..., saved)
            @test isempty(differences(contents(H._checkpoint_state(run...)), contents(saved)))
        end
    end
end

@testset "Cold ionization and elastic replay near zero optical depth" begin
    for T in (Float32, Float64)
        g = FourierGrid((2,), (one(T),))
        q = nextfloat(zero(T))
        # The rounded norm can also turn a depth just below half into a
        # value just above it. A zero draw distinguishes both cases.
        below = T === Float32 ? (1, 9, 9, 0.0061350847) : (1, 2, 15, 0.014907119849998597)
        for (y, z, a, h) in ((5 / 8, 0, 1, 4 / 5), (1 / 2, eps(T), 1, 1), below),
            elastic in (true, false)

            ps = together(g, [(T(1 / 4),)]; speed = 0)
            ps[1].v[2][1], ps[1].v[3][1] = T(y), T(z)
            dt, rate = T(h), a * q
            hit = (a * Q(dt))^2 * (Q(T(y))^2 + Q(T(z))^2) > 1 // 4
            options = if elastic
                gas = (; nσ = rate, mass = 1, velocity = (0, 0, 0), rng = Xoshiro(1, 0, 1, 0))
                (; neutral_inventory = 0, cross_section = 0, elastic_neutral = gas)
            else
                (; neutral_inventory = 1, cross_section = rate, rng = Xoshiro(0, 1, 0, 0))
            end
            st, _ = started(g, ps; E_iz = 0, options...)
            policy = H._checkpoint_state(st, ps).source_policy
            step!(st, ps, dt)
            changed = elastic ? ps[1].v[2][1] != T(y) : st.last.events == 1
            @test changed == hit
            saved = H._checkpoint_state(st, ps)
            @test (saved.source_policy !== policy) == hit
            H._restore_checkpoint_state!(st, ps, saved)
            @test isempty(differences(contents(saved), contents(H._checkpoint_state(st, ps))))
            if hit
                wrong = merge(saved, (source_policy = policy,))
                @test_throws ArgumentError H._validate_checkpoint_state(wrong, st)
            end
        end
    end
end

@testset "A saved cold birth uses the rate precision of its original sampler" begin
    for T in (Float32, Float64), moving in (false, true)
        function run(stock, speed)
            g = FourierGrid((2,), (one(T),))
            ps = together(g, [(T(1 / 4),)]; speed = 0, weight = 3 / 4)
            drift = (zero(T), T(moving), zero(T))
            ps[1].v[2][1] = T(speed) + drift[2]
            rng = Xoshiro(0, 1, 0, 0)
            @test iszero(rand(copy(rng), T))
            pair = started(
                g,
                ps;
                neutral_inventory = stock,
                cross_section = nextfloat(zero(T)),
                E_iz = 0,
                neutral_velocity = drift,
                rng,
            )
            step!(pair..., 1)
            return pair
        end
        # In units of the smallest subnormal the earlier sampler rounded
        # 3/4 to one before multiplying by 5/8. The new depth 15/32 rounds
        # to zero. A zero draw separates the two decisions.
        old = run(1, 5 / 8)
        legacy = merge(H._checkpoint_state(old...), (initial_neutral = Q(3 // 4),))
        fresh = run(3 / 4, 5 / 8)
        @test (legacy.last.events, fresh[1].last.events) == (1, 0)
        H._restore_checkpoint_state!(fresh..., legacy)
        @test isempty(differences(contents(H._checkpoint_state(fresh...)), contents(legacy)))

        # In the other direction 11/8 times 3/8 gives 33/64, just over
        # half a unit. Rounding the rate first would prevent this birth.
        exact = run(11 / 8, 3 / 8)
        record = H._checkpoint_state(exact...)
        @test record.last.events == 1
        @test record.source_policy !== legacy.source_policy
        H._restore_checkpoint_state!(exact..., record)
        for (pair, state, policy) in
            ((fresh, legacy, record.source_policy), (exact, record, legacy.source_policy))
            wrong = merge(state, (source_policy = policy,))
            check_rejected(
                () -> H._restore_checkpoint_state!(pair..., wrong),
                "matching ordered primary",
                pair...,
            )
        end
    end
end

@testset "Rounding a tiny elastic radius cannot trigger an ionization" begin
    for T in (Float32, Float64)
        tiny = nextfloat(zero(T))
        g = FourierGrid((2,), (one(T),))
        # Both radii are about 9/16 of a subnormal unit. For seed 5 the
        # impulse components in these units are 0.121, 0.024 and 0.348.
        # Rounding the radius first leaves a spurious unit along z.
        for (mass, u) in ((9eps(T) / 16, floatmin(T)), (tiny, T(9 / 16)))
            gas = (; nσ = inv(u), mass, velocity = (u, zero(T), zero(T)), rng = Xoshiro(5))
            ps = together(g, [(T(1 / 4),)]; speed = 0)
            st, _ = started(
                g,
                ps;
                neutral_inventory = 1,
                cross_section = inv(floatmin(T)),
                E_iz = 0,
                rng = Xoshiro(888),
                elastic_neutral = gas,
            )
            step!(st, ps, inv(eps(T)))
            @test all(iszero, ps[1].v)
            @test iszero(st.last.events) && st.rng == Xoshiro(888)
        end
    end
end

@testset "An elastic impulse just above the subnormal midpoint can ionize" begin
    for (T, units, mass) in ((Float32, 2, 0.67932713f0), (Float64, 5, 0.1930459943118172))
        tiny = nextfloat(zero(T))
        velocity = (units * tiny, zero(T), zero(T))
        rate = inv(floatmin(T))
        gas = (; nσ = rate, mass, velocity, rng = Xoshiro(5))
        rng = copy(gas.rng)
        ntuple(_ -> randn(rng, T), 3)
        rand(rng, T)
        cosine = 2Q(rand(rng, T)) - 1
        rand(rng, T)
        # In units of tiny, the outgoing z component is just above 1/2.
        # Rounding the scaled product first instead produces a tie at zero.
        z = units * Q(mass) * cosine / (1 + Q(mass))
        @test 1 // 2 < z < 3 // 2

        g = FourierGrid((2,), (one(T),))
        ps = together(g, [(T(1 / 4),)]; speed = 0)
        st, _ = started(
            g,
            ps;
            neutral_inventory = 1,
            cross_section = rate,
            E_iz = 0,
            rng = Xoshiro(888),
            elastic_neutral = gas,
        )
        # A speed of one subnormal unit gives an optical depth of 64.
        step!(st, ps, T(64) / eps(T))
        @test map(first, ps[1].v) == (zero(T), zero(T), tiny)
        @test st.elastic.rng == rng
        @test st.elastic.last.bath_energy == -Q(tiny)^2 / 2
        @test st.last.events == 1 && st.nextid == 5
        H._validate_checkpoint_state(H._checkpoint_state(st, ps), st)

        # Translate both velocities by the same normal speed. The kick is unchanged,
        # and one subnormal unit still separates adjacent speeds at this drift.
        drift = nextfloat(floatmin(T), 2)
        shifted = merge(gas, (; velocity = (units * tiny, zero(T), drift)))
        for target in (drift, nextfloat(drift))
            ps = together(g, [(T(1 / 4),)]; speed = 0)
            ps[1].v[3][1] = drift
            run = started(
                g,
                ps;
                neutral_inventory = 1,
                cross_section = rate,
                E_iz = 0,
                neutral_velocity = (zero(T), zero(T), target),
                rng = Xoshiro(888),
                elastic_neutral = shifted,
            )
            step!(run..., T(64) / eps(T))
            st = first(run)
            @test map(first, ps[1].v) == (zero(T), zero(T), nextfloat(drift))
            @test st.elastic.rng == rng
            @test st.elastic.last.bath_momentum == (0, 0, -Q(tiny))
            @test (st.last.events, st.nextid) == (target == drift ? (1, 5) : (0, 3))
            @test (st.rng == Xoshiro(888)) == (target != drift)
            H._validate_checkpoint_state(H._checkpoint_state(run...), st)
        end
    end
end

@testset "A cold elastic encounter preserves a resolved common drift" begin
    for T in (Float32, Float64)
        # Each transverse kick is at most 2/3 of eps(T)/16. Rounding
        # the two terms of the centre separately moves the drift by one ulp.
        g = FourierGrid((4,), (one(T),))
        u, speed = T(385 / 256), eps(T) / 16
        velocity = (zero(T), u, zero(T))
        rate = T(64) / speed
        for source in
            ((; nσ = rate), (; inventory = 128, cross_section = rate / 128, thermal_energy = 0))
            ps = together(g, [(T(1 / 8),)]; speed = 0)
            ps[1].v[2][1], ps[1].v[3][1] = u, speed
            plain = deepcopy(ps[1])
            rng = Xoshiro(42)
            collide_neutral_mcc!(plain, 1; nσ = rate, T_n = 0, m_n = 2, u_n = velocity, rng)
            @test only(plain.v[2]) == u
            @test only(plain.v[3]) != speed
            gas = (; source..., mass = 2, velocity, rng = Xoshiro(42))
            st, _ = started(
                g,
                ps;
                neutral_inventory = 0,
                cross_section = 0,
                E_iz = 0,
                elastic_neutral = gas,
            )
            step!(st, ps, 1)
            @test ps[1].v == plain.v
            @test iszero(st.elastic.last.bath_momentum[2])
            @test st.elastic.rng == rng
        end
    end
end

@testset "An axial elastic collision cannot erase the primary's ionizing speed" begin
    g = FourierGrid((2,), (1.0f0,))
    fast = 2.0f0^28
    for (incident, target) in ((1.0f0, fast), (fast, 1.0f0))
        ps = together(g, [(0.25f0,)]; speed = 0)
        ps[1].v[3][1] = incident
        gas = (nσ = 1, mass = 1, velocity = (0, 0, target), rng = Xoshiro(4, 4, 4, 0))
        rng = copy(gas.rng)
        ntuple(_ -> randn(rng, Float32), 3)
        rand(rng, Float32)
        @test iszero(rand(rng, Float32)) # outgoing relative velocity points along -z
        rand(rng, Float32)
        run = started(
            g,
            ps;
            neutral_inventory = 1,
            cross_section = CERTAIN,
            E_iz = 3 / 8,
            elastic_neutral = gas,
        )
        step!(run..., 1)
        # Equal masses leave the primary at speed one in both cases.
        # Paying 3/8 energy then leaves speed 1/2.
        st = first(run)
        @test st.elastic.rng == rng
        @test st.elastic.last.bath_energy == (Q(incident)^2 - 1) / 2
        @test st.last.events == 1 && st.nextid == 5
        @test ps[1].v[3][1] ≈ 0.5f0 rtol = 6eps(Float32)
        H._validate_checkpoint_state(H._checkpoint_state(run...), st)
    end
end

@testset "A light neutral cannot supply a spurious ionization impulse" begin
    for T in (Float32, Float64)
        mn, u, speed =
            T === Float32 ? (T(2^-16), T(259 / 256), T(2^-10)) :
            (T(1e-10), T(2053 / 2048), T(2^-25))
        # The impact target moves with the primary. Whatever direction is
        # drawn, the relative speed after scattering is at most twice the
        # elastic radius. Even this maximum is below the ionization threshold.
        @test 2 * Q(mn) * Q(speed) / (1 + Q(mn)) < Q(eps(T)) / 2
        g = FourierGrid((5,), (one(T),))
        ps = together(g, [(T(1 / 8),)]; speed = 0)
        ps[1].v[2][1] = ps[2].v[2][1] = u
        gas = (nσ = 64 / speed, mass = mn, velocity = (zero(T), u, speed), rng = Xoshiro(42))
        st, _ = started(
            g,
            ps;
            neutral_inventory = 1,
            neutral_velocity = (zero(T), u, zero(T)),
            cross_section = 64 / eps(T),
            E_iz = eps(T)^2 / 8,
            elastic_neutral = gas,
        )
        initial = copy(st.rng)
        step!(st, ps, 1)
        @test ps[1].v[2][1] == u
        @test !iszero(ps[1].v[3][1])
        @test iszero(st.elastic.last.bath_momentum[2])
        @test iszero(st.last.events) && st.nextid == 3 && st.rng == initial
        @test electrostatic_diagnostics(st, ps).neutral_remaining == 1

        # The radius can be small even when twice the relative speed overflows.
        for sign in (-1, 1)
            p = ParticleSet{1,T}(1; q = -1, m = ldexp(one(T), precision(T) + 6))
            p.v[2][1] = u
            drift = (zero(T), sign * floatmax(T), zero(T))
            collide_neutral_mcc!(
                p,
                1;
                nσ = 1,
                T_n = 0,
                m_n = floatmin(T),
                u_n = drift,
                rng = Xoshiro(42),
            )
            @test only(p.v[2]) == u
            @test !iszero(only(p.v[3]))
        end
    end
end

@testset "Elastic collisions precede ionization, $kind" for kind in (:prescribed, :recoiling)
    dt, species = 1 / 32, plasma(LINE, 40)
    drift, thermal = (0.5, 0.25, -0.125), kind === :recoiling ? 0.25 : 0.0
    # The mass of the recoiling gas is 32 and its density times the area is 16.
    source =
        kind === :prescribed ? (; nσ = 16) :
        (; inventory = 8, cross_section = 1, thermal_energy = 3 / 2 * 32 * thermal^2)
    options = (; cross_section = 1.5, neutral_inventory = 20, E_iz = 1 / 16)
    elastic_neutral = (; source..., mass = 4, velocity = drift, rng = Xoshiro(8))
    st = init!(ionizing(LINE, species; options..., elastic_neutral), species)
    before = moved(LINE, species, dt)
    entered = deepcopy(before[1])
    gas = (; nσ = 16, T_n = 4 * thermal^2, m_n = 4, u_n = drift)
    rng = Xoshiro(8)
    collide_neutral_mcc!(before[1], dt; gas..., rng)
    function rates(p)
        speed = sqrt(Float64(sum(abs2, velocity(before[1], p))))
        return [speed^2 / 4 > 1 / 16 ? 20 / 0.5 * 1.5 * speed : 0.0]
    end
    events = [(p, (0, 0, 0)) for (p, _) in chosen(Xoshiro(3), 40, dt, rates)]
    step!(st, species, dt)
    @test check_batch(st, species, before, events, dt).events > 0
    # The next step goes on with new random numbers.
    @test H._checkpoint_state(st, species).elastic_rng == rng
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
    momentum = 32 .* Q.(drift) .+ push
    bulk = sum(abs2, momentum) / 64
    @test (reservoir.mass, collect(reservoir.momentum)) == (32, momentum)
    @test reservoir.energy == 3 + 16 * sum(abs2, Q.(drift)) + gain
    @test reservoir.thermal_energy == reservoir.energy - bulk
    @test collect(reservoir.bulk_velocity) ≈ momentum ./ 32 rtol = 2eps()
    @test reservoir.thermal_speed ≈ sqrt(reservoir.thermal_energy / 48) rtol = 2eps()
    @test reservoir.temperature_energy == reservoir.thermal_energy / 12
    @test d.last.bath_bulk_change == bulk - 16 * sum(abs2, Q.(drift))
    @test d.last.bath_thermal_change == gain - d.last.bath_bulk_change
end

@testset "A refused step changes nothing" begin
    options = (; cross_section = CERTAIN, E_iz = 1 / 16)
    function start(; neutral_inventory = 100, more...)
        ps = plasma(LINE, 8)
        model = ionizing(LINE, ps; options..., neutral_inventory, more...)
        return init!(model, ps), ps
    end
    # The last electron needs more than the rest of the stock.
    st, species = start(; neutral_inventory = 1.25)
    check_rejected("remaining neutral inventory", st, species) do
        step!(st, species, 1 / 64)
    end
    streams = map(row -> merge(row, (; fraction = 1)), STREAMS)
    st, species = start(; neutral_inventory = 2.6, neutral_streams = streams)
    check_rejected("target stream inventory", st, species) do
        step!(st, species, 1 / 64)
    end
    gas = (; inventory = 1e-3, cross_section = 1e6, thermal_energy = 0, mass = 1e-3)
    st, species = start(; elastic_neutral = (; gas..., velocity = (0, 0, 0), rng = Xoshiro(8)))
    check_rejected("exceeds the neutral reservoir", st, species) do
        step!(st, species, 1 / 64)
    end
end

@testset "A rejected birth leaves the same draw and particle for retry" begin
    function fresh()
        return started(
            UNIT,
            together(UNIT, spread(1));
            neutral_inventory = 1 / 2,
            cross_section = CERTAIN,
            E_iz = 1 / 16,
        )
    end
    run, control = fresh(), fresh()
    st, species = run
    check_rejected(() -> step!(run..., 1 / 16), "remaining neutral inventory", run...)
    before = saved_state(run...)
    # The failed batch left staged rows. A second attempt must refuse an alias
    # before copying, moving or growing any of the live particle arrays.
    trial = st.inner.collection.staged[1]
    positions = trial.x
    trial.x = species[1].x
    @test_throws "must not alias staged particles" step!(run..., 1 / 16)
    trial.x = positions
    @test !st.busy[]
    @test isempty(differences(saved_state(run...), before))
    # Both species move together at unit speed. At this shorter duration the
    # optical depth is half the first draw, so that draw cannot ionize.
    h = rand(copy(st.rng)) / CERTAIN
    @test h > 0
    step!(run..., h)
    step!(control..., h)
    @test st.last.events == 0
    @test isempty(differences(saved_state(run...), saved_state(control...)))
end

@testset "An ionizing collision shares the energy between three particles" begin
    # The electron at speed 3 and the target of mass 5 at speed 1 have 5/3 of energy in the frame
    # of their centre of mass, and the binding takes 1. A target at speed 2 leaves only 5/12.
    slow, fast = (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)
    streams = map(u -> (fraction = 1, velocity = u), (slow, fast))
    impact_recoil = (neutral_mass = 5, electron_fraction = 1 / 4)
    options = (; E_iz = 1, cross_section = CERTAIN, impact_recoil, neutral_inventory = 64)
    for target in ((; neutral_velocity = slow), (; neutral_streams = streams))
        run = started(UNIT, together(UNIT, spread(8); speed = 3); options..., target...)
        step!(run..., 1 / 16)
        d = electrostatic_diagnostics(run...)
        (; last, total) = d.impact_recoil
        @test (d.last_ionization.events, d.neutral_remaining) == (8, 56)
        @test (last.kinetic_before, last.momentum_before) == (56, (64, 0, 0))
        @test (last.available, last.binding) == (16 // 3, 8) && total == last
        @test last.neutral_debit == (mass = 40, energy = 20, momentum = (40, 0, 0))
        haskey(target, :neutral_streams) &&
            @test d.neutral_stream_stock.last.debited_weight == (8, 0)
        rounding = last.electron_mode_rounding + last.ion_mode_rounding + last.lab_rounding
        @test last.kinetic_after - last.kinetic_before + last.binding == rounding
        @test abs(rounding) <= 256eps()
        @test maximum(abs, last.momentum_rounding) <= 64eps()
        electrons, ions = run[2]
        @test kinetic(electrons) + kinetic(ions, 9:16) == last.kinetic_after
        for p = 1:8
            @test electrons.x[1][p] == electrons.x[1][p+8] == ions.x[1][p+8]
            a, b, ion = velocity(electrons, p), velocity(electrons, p + 8), velocity(ions, p + 8)
            # A quarter of the remaining 2/3 separates the electrons, and the rest drives the ion.
            @test sum(abs2, a .- b) / 4 ≈ 1 / 6 atol = 64eps()
            @test 2 * sum(abs2, (a .+ b) ./ 2 .- ion) / 3 ≈ 1 / 2 atol = 64eps()
        end
        @test length(unique(electrons.v[2])) == 16
    end
    run = started(
        UNIT,
        together(UNIT, spread(8); speed = 3);
        options...,
        neutral_inventory = 7.5,
        neutral_velocity = slow,
    )
    check_rejected(() -> step!(run..., 1 / 16), "remaining neutral inventory", run...)
end

@testset "Older impact momenta must fit the kinetic energy" begin
    stream = (fraction = 1, velocity = (0, 0, 0))
    for neutral_streams in (nothing, (stream,))
        function depleted()
            run = started(
                UNIT,
                together(UNIT, [(1 / 4,)]);
                neutral_inventory = 1,
                neutral_streams,
                cross_section = CERTAIN,
                E_iz = 1 / 8,
                impact_recoil = (neutral_mass = 5, electron_fraction = 0.4),
            )
            step!(run..., 1 / 16)
            @test run[1].last.events == 1
            return run
        end
        # The second step is idle. Only the totals retain the first
        # impact of a unit-mass electron on a stationary target of mass 5.
        # Its incoming energy is 1/2, including 1/12 in the center of mass.
        check_restart(
            depleted,
            (st, ps) -> step!(st, ps, 1 / 16);
            refused = [
                "primary moments do not balance" =>
                    put(Q(1000), :total_impact, :momentum_before, 1),
                "incoming momentum exceeds" => put(Q(1 // 3), :total_impact, :available),
                # A smaller relative energy leaves ample center-of-mass
                # energy but disagrees with the original target velocity.
                "target velocities" => put(Q(7 // 48), :total_impact, :available),
                "outgoing momentum exceeds" => put(Q(1000), :total_impact, :momentum_after, 1),
                "momentum change exceeds" =>
                    put(x -> x - 1 // 64, :total_impact, :momentum_after, 1),
                "velocity dispersion" => put(x -> x - 1 // 64, :total, :kinetic_loss),
                # Both changes retain the exact sum of the three rounding terms.
                "energy change exceeds" =>
                    put(raise, :total_impact, :electron_mode_rounding) ∘
                    put(lower, :total_impact, :ion_mode_rounding),
                "energy change exceeds" =>
                    put(raise, :total_impact, :lab_rounding) ∘
                    put(raise, :total_impact, :kinetic_after),
                "outgoing primary moments" => put(Q(1000), :total, :recoil, 1),
                "outgoing primary moments" => put(Q(1000), :total, :kinetic_loss),
                "earlier newborn moments" => put(Q(-1000), :total, :kinetic_loss),
                "earlier newborn momentum" => put(Q(1000), :total, :birth_phase_momentum, 1),
            ],
        )
        if neutral_streams !== nothing
            run = depleted()
            step!(run..., 1 / 16)
            # This change preserves the lab loss and alters the frame work.
            check_damage(
                run,
                "target velocities" => put(lower, :total, :kinetic_loss) ∘ put(raise, :bath_work),
            )
        end
    end
end

@testset "Earlier reactions require a cross section at the incident energy" begin
    for impact in (nothing, (neutral_mass = 5, electron_fraction = 0.4))
        build(law) = started(
            UNIT,
            together(UNIT, [(1 / 4,)]),
            neutral_inventory = 1,
            E_iz = 1 / 8,
            impact_recoil = impact,
            cross_section = law,
        )
        run = build(table((0, 0.25, 1), (CERTAIN, CERTAIN, CERTAIN), :zero))
        foreach(_ -> step!(run..., 1 / 16), 1:2)
        saved = H._checkpoint_state(run...)
        @test saved.total.events == 1 && saved.last.events == 0
        # A stationary target fixes the impact energy at 5/12. Without
        # recoil the one primary's loss and momentum change require at
        # least 1/2. Neither table has area at those energies.
        for limit in (1 / 8, 1 / 4)
            reader = build(table((0, limit, 1), (CERTAIN, 0, 0)))
            section = H._checkpoint_state(reader...).cross_section
            damaged = (; saved..., cross_section = section)
            check_rejected(
                () -> H._restore_checkpoint_state!(reader..., damaged),
                "available cross section",
                reader...,
            )
        end
    end

    # The two beams strike different streams with the same relative
    # velocity. Their common energy 5/12 cannot lie inside a zero-area gap.
    function beams(areas)
        ps = together(UNIT, spread(2); speed = 0)
        foreach(pop -> pop.v[2] .= (1, 2), ps)
        return started(
            UNIT,
            ps;
            neutral_inventory = 2,
            neutral_streams = (
                (fraction = 1, velocity = (0, 0, 0)),
                (fraction = 1, velocity = (0, 1, 0)),
            ),
            E_iz = 1 / 8,
            impact_recoil = (neutral_mass = 5, electron_fraction = 0.4),
            cross_section = table((0, 0.25, 0.5, 1), areas, :zero),
        )
    end
    run = beams((CERTAIN, CERTAIN, CERTAIN, CERTAIN))
    foreach(_ -> step!(run..., 1 / 16), 1:2)
    saved = H._checkpoint_state(run...)
    @test saved.birth_targets == [1, 2]
    reader = beams((CERTAIN, 0, 0, CERTAIN))
    section = H._checkpoint_state(reader...).cross_section
    damaged = (; saved..., cross_section = section)
    check_rejected(
        () -> H._restore_checkpoint_state!(reader..., damaged),
        "available cross section",
        reader...,
    )
end

@testset "Earlier ionization must account for the primary and both newborns" begin
    function depleted(g, loss)
        run = started(
            g,
            together(g, [(1 / 4,)]);
            neutral_inventory = 1,
            neutral_streams = ((fraction = 1, velocity = (0, 0, 0)),),
            cross_section = CERTAIN,
            E_iz = loss,
        )
        step!(run..., 1 / 16)
        @test run[1].last.events == 1
        return run
    end
    check_restart(
        () -> depleted(UNIT, 1 / 8),
        (st, ps) -> step!(st, ps, 1 / 16);
        refused = [
            "recoil exceeds" => put(Q(1000), :total, :recoil, 1),
            "single cooling loss" => put(Q(0), :total, :recoil, 1),
            "binding energy bound" => put(Q(1000), :total, :kinetic_loss),
            "target work exceeds" => put(Q(1), :bath_work),
            "earlier newborn momentum" => put(Q(1000), :total, :birth_phase_momentum, 1),
            "source field work" => put(Q(-1 // 3), :total, :field_rounding),
        ],
    )
    # With no derivative modes the field must vanish at every earlier step.
    run = depleted(FourierGrid((2,), (1.0,)), 0)
    step!(run..., 1 / 16)
    check_damage(
        run,
        "zero binding energy" => put(Q(1), :total, :kinetic_loss),
        "source field work" => put(Q(-1), :total, :field_rounding),
    )
end

@testset "Earlier newborns cannot receive an impulse along a field-free axis" begin
    for n in (2, 4)
        g = FourierGrid((n,), (1.0,))
        ps = together(g, [(1 / 8,)]; speed = 0)
        ps[1].v[2][1] = 2
        run = started(g, ps; neutral_inventory = 1, cross_section = CERTAIN, E_iz = 1 / 8)
        foreach(_ -> step!(run..., 1 / 16), 1:2)
        @test run[1].last.events == 0 && run[1].total.events == 1
        # Extra kinetic energy keeps the mass-weighted Cauchy bound valid.
        energy = put(Q(1), :total, :birth_phase_energy)
        impulse = put(Q(1), :total, :birth_phase_momentum, 2)
        check_damage(run, "earlier birth impulse" => (impulse ∘ energy))
        if n == 2
            check_damage(run, "earlier birth energy" => energy)
        end
    end
end

@testset "An untouched primary must have a chance to escape ionization" begin
    function batch(velocity; positions = spread(length(velocity)), options...)
        ps = together(UNIT, positions; speed = 0)
        ps[1].v[2] .= velocity
        run = started(
            UNIT,
            ps;
            neutral_inventory = 8,
            cross_section = CERTAIN,
            E_iz = 1 / 8,
            options...,
        )
        step!(run..., 1 / 16)
        return run
    end
    refusal = "survivors require a chance to escape ionization"
    for options in (
        (;),
        (neutral_velocity = (0.0, 1 / 4, 0.0),),
        (neutral_streams = STREAMS,),
        (cross_section = table((0, 4), (CERTAIN, CERTAIN)),),
    )
        # Editing the transverse speed leaves the line charge, positions
        # and fields intact but forces another birth.
        run = batch((2, 0); E_iz = 1 / 2, options...)
        @test run[1].last.events == 1
        check_damage(run, refusal => put(2.0, :inner, :species, 1, :v, 2, 2))
        idle = batch((0,); E_iz = 1 / 2, options...)
        @test iszero(idle[1].last.events)
        check_damage(idle, refusal => put(2.0, :inner, :species, 1, :v, 2, 1))
    end
    # The one birth cools its primary from 5/8 to 3/8, below threshold.
    # A different primary cannot explain this birth, even if the two
    # positions coincide. The measured recoil fixes the incoming speed.
    for positions in (spread(2), fill((1 / 8,), 2))
        run = batch((0, 5 / 8); positions)
        @test run[2][1].v[2][2] == 3 / 8
        check_damage(run, refusal => put(2.0, :inner, :species, 1, :v, 2, 1))
    end

    # A certain hit at the final A cannot be the A in births A,B.
    # Matching the births and the forced hits independently accepts it.
    a, b = (1 / 8,), (3 / 8,)
    run = batch((5 / 8, 5 / 8, 0); positions = (a, b, a))
    @test run[1].last.events == 2
    check_damage(run, refusal => put(1.0, :inner, :species, 1, :v, 2, 3))

    # The optional first A must be skipped to fit the later required A.
    run = batch((0, 0, 2, 5 / 8, 5 / 8); positions = (a, b, a, b, b))
    @test run[1].last.events == 3
    mktempdir() do d
        file = joinpath(d, "repeated")
        save_checkpoint(file, run...)
        @test load_checkpoint!(run..., file) === run[1]
    end

    # The largest draw can still miss at optical depth 37.
    rng = Xoshiro(0, 1, 0, typemax(UInt64))
    @test rand(copy(rng)) == prevfloat(1.0) == -expm1(-37.0)
    miss = batch((1,); rng, cross_section = 74)
    @test iszero(miss[1].last.events)
    H._restore_checkpoint_state!(miss..., H._checkpoint_state(miss...))
end

@testset "A run continues from a file" begin
    law = table((0, 1), (1 / 8, 1 / 8))
    function source(cross_section; options...)
        settings = (; cross_section, neutral_inventory = 64, E_iz = 1 / 8, options...)
        return () -> started(UNIT, together(UNIT, spread(16); speed = 1.5); deepcopy(settings)...)
    end
    wind = (; neutral_velocity = TARGET)
    streams = (; neutral_streams = STREAMS)
    impact = (; impact_recoil = (neutral_mass = 5, electron_fraction = 0.4))
    elastic = (mass = 4, velocity = (0.1, 0, 0), rng = Xoshiro(8))
    gas = (; elastic..., inventory = 64, cross_section = 1 / 8, thermal_energy = 40)
    check_sources(
        1 => source(1 / 8),
        2 => source(1 / 8; wind...),
        3 => source(1 / 8; streams...),
        4 => source(1 / 8; wind..., elastic_neutral = (; elastic..., nσ = 4)),
        5 => source(1 / 8; elastic_neutral = gas),
        6 => source(law),
        7 => source(law; wind...),
        8 => source(law; streams...),
        15 => source(1 / 8; impact..., wind...),
        16 => source(law; impact..., wind...),
        17 => source(1 / 8; impact..., streams...),
        18 => source(law; impact..., streams...),
    )

    # Schema 1 has no earlier clock or primary witnesses. On the first
    # step the carried interval and the latest receipt still fix both totals.
    function swap_births(state)
        # Swap both members of two pairs. The charge, field and inventory
        # are unchanged, but the order no longer agrees with the primaries.
        for ps in state.inner.species
            x = ps.x[1]
            x[end-1], x[end] = x[end], x[end-1]
        end
        return state
    end
    check_restart(
        source(CERTAIN),
        (st, ps) -> step!(st, ps, 1 / 16);
        refused = [
            "first interval must equal" => put(raise, :time),
            "no earlier births" => put(raise, :total, :kinetic_loss),
            "no earlier births" => put(raise, :total, :field_rounding),
            "no earlier births" => put(raise, :total, :recoil, 2),
            "matching ordered primary" => swap_births,
        ],
    )
    # On later steps the represented sum can round away an earlier duration.
    tiny = source(0)()
    step!(tiny..., 2.0^-60)
    step!(tiny..., 1)
    @test electrostatic_diagnostics(tiny...).time == 1
    # Two resolved intervals cannot end before four times floatmin.
    short = source(0)()
    foreach(_ -> step!(short..., 2floatmin(Float64)), 1:2)
    check_damage(short, "cannot reach its source clock" => put(3floatmin(Float64), :time))

    # With no motion along the line, only the original electron ionizes.
    # The first two batches each exhaust one neutral. A shorter history
    # would put both births in the first step, before the second primary exists.
    seeds = together(UNIT, spread(1); speed = 0)
    seeds[1].v[2][1] = 2
    run = started(UNIT, seeds; neutral_inventory = 2, cross_section = CERTAIN, E_iz = 1 / 8)
    foreach(_ -> step!(run..., 1 / 8), 1:3)
    @test (run[1].last.events, run[1].total.events) == (0, 2)
    wrong_field = "saved electric field differs from Poisson replay"
    check_damage(
        run,
        "earlier births exceed the available primaries" => put(2, :step),
        "saved charge differs" => put(raise, :inner, :ne, 2),
        wrong_field => put(200.0, :inner, :E, 1, 2),
        wrong_field => put(eps(), :inner, :E, 3, 1),
        "must not alias solver scratch" => put(H._espic_collection(run[1].inner).ne, :inner, :ne),
    )
    run[1].inner.E[1][2] = 200
    in_directory() do directory
        file = joinpath(directory, "state")
        write(file, "previous")
        @test_throws wrong_field save_checkpoint(file, run...)
        @test read(file, String) == "previous"
        @test_throws wrong_field archive_run(file, run...; rng_seed = 3)
        @test read(file, String) == "previous"
    end

    # A different FFT plan may round active components differently. Check
    # the saved bits survive, but refuse a finite change on a charged grid.
    charged = started(UNIT, plasma(UNIT, 8); neutral_inventory = 0, cross_section = 0, E_iz = 1)
    step!(charged..., 1 / 16)
    field = charged[1].inner.E[1]
    @test !iszero(maximum(abs, field))
    check_damage(
        charged,
        wrong_field => put(raise, :inner, :E, 1, 1),
        wrong_field => put(eps(), :inner, :E, 2, 1),
    )
    nearby = nextfloat(field[1])
    record = put(nearby, :inner, :E, 1, 1)(H._checkpoint_state(charged...))
    H._restore_checkpoint_state!(charged..., record)
    @test isequal(field[1], nearby)

    # A fixed total charge and debit do not establish the weights of
    # the two primaries. Only one previous interval is available here.
    seeds = together(UNIT, spread(2); speed = 0, weight = [1, 2])
    seeds[1].v[2] .= 2
    run = started(UNIT, seeds; neutral_inventory = 3, cross_section = CERTAIN, E_iz = 1 / 8)
    foreach(_ -> step!(run..., 1 / 8), 1:2)
    @test (run[1].last.events, run[1].total.events) == (0, 2)
    function earlier(first, second)
        return function (state)
            record = deepcopy(state)
            for ps in record.inner.species
                ps.weight[3:4] .= (first, second)
            end
            return record
        end
    end
    message = "earlier births lack ordered primaries"
    check_damage(run, message => earlier(0.5, 2.5), message => earlier(2, 1))
    # With two earlier batches the sequence 2 then 1 is possible.
    @test H._ionizing_es_previous_primaries([1.0, 2, 2, 1], 2, 2, 3) === nothing

    start = source(1 / 8)
    run = start()
    step!(run..., 1 / 16)
    last_ion(v) = [v[1:(end-1)]; v[end] + 1]
    check_damage(
        run,
        "global id high-water mark differ" => put(raise, :nextid),
        "primed checkpoint must be initialized" => put(false, :inner, :initialized),
        "requires its Xoshiro runtime" => put(v"1.0", :runtime, :julia),
        "source configuration differs" => put(raise, :E_iz),
        "counts or global id" => put(raise, :total, :events),
        "invalid represented ionization exchange" => put(raise, :last, :neutral),
        "requires neutral total charge" => put(raise, :inner, :species, 1, :weight, 1),
        "newborn" => put(last_ion, :inner, :species, 2, :v, 2),
        "co-location" => put(last_ion, :inner, :species, 2, :x, 1),
    )

    run = source(1 / 8; elastic_neutral = gas)()
    step!(run..., 1 / 16)
    check_damage(
        run,
        "elastic exchange disagrees" => put(raise, :last_elastic, :bath_energy),
        "source RNGs must be independent" =>
            state -> (; state..., elastic_rng = state.ionization.rng),
    )
end

@testset "Invalid particles, targets and laws are refused" begin
    species = together(UNIT, spread(2))
    base = (; neutral_inventory = 4, cross_section = 1, E_iz = 1)
    start(; options...) = ionizing(UNIT, species; base..., options...)
    law(energy, area, above = :hold) = start(; cross_section = table(energy, area, above))
    streams(rows...) = start(; neutral_streams = rows)
    still, gas = (0, 0, 0), (mass = 1, velocity = (0, 0, 0), rng = Xoshiro(8))
    elastic(; more...) = start(; elastic_neutral = (; gas..., more...))
    recoil(; more...) = elastic(; inventory = 1, cross_section = 1, thermal_energy = 1, more...)
    impact(mass, fraction) =
        start(; impact_recoil = (neutral_mass = mass, electron_fraction = fraction))
    function changed(change!)
        ps = together(UNIT, spread(2))
        change!(ps)
        return ionizing(UNIT, ps; base...)
    end
    check_inputs(
        "neutral_inventory" => () -> ionizing(UNIT, species; cross_section = 1, E_iz = 1),
        "neutral_inventory must be finite" => () -> start(; neutral_inventory = -1),
        "E_iz must be finite" => () -> start(; E_iz = NaN),
        "must survive conversion" => () -> start(; E_iz = big"1e-400"),
        "must survive conversion" => () -> start(; neutral_inventory = big"1e-400"),
        "must survive conversion" => () -> start(; cross_section = big"1e-400"),
        "real area or an energy" => () -> start(; cross_section = (; energy = (0, 1))),
        "equal energy and area sequences" => () -> law((0, 1), (1, 1, 1)),
        "at least two knots" => () -> law((0,), (1,)),
        "must be :hold or :zero" => () -> law((0, 1), (1, 1), :linear),
        "strictly increasing" => () -> law((0, 1, 1), (1, 1, 1)),
        "finite nonnegative reals" => () -> law((-1, 1), (1, 1)),
        "three real components" => () -> streams((fraction = 1, velocity = 1)),
        "survive precision conversion" =>
            () -> start(; neutral_velocity = (big"1e-400", big"0.0", big"0.0")),
        "use neutral_streams or neutral_velocity" =>
            () -> start(; neutral_velocity = (1, 0, 0), neutral_streams = STREAMS),
        "must be a nonempty tuple" => () -> streams(),
        "needs a fraction and a velocity" => () -> streams((; fraction = 1)),
        "stream fraction must be finite" => () -> streams((fraction = 0, velocity = still)),
        "distinct represented velocities" => () -> streams(STREAMS[1], STREAMS[1]),
        "requires mass, velocity and a Xoshiro" => () -> start(; elastic_neutral = (; mass = 1)),
        "requires nσ or inventory" => () -> elastic(),
        "different Xoshiro starting states" => () -> elastic(; nσ = 1, rng = Xoshiro(3)),
        "elastic neutral nσ must be finite" => () -> elastic(; nσ = 0),
        "elastic neutral mass must be finite" => () -> elastic(; nσ = 1, mass = -1),
        "elastic neutral inventory must be finite" => () -> recoil(; inventory = 0),
        "must survive grid conversion" => () -> recoil(; thermal_energy = big"1e-400"),
        "times cross section must be represented" =>
            () -> recoil(; inventory = 1e-200, cross_section = 1e-200),
        "requires neutral_mass and electron_fraction" =>
            () -> start(; impact_recoil = (; neutral_mass = 5)),
        "strictly between zero and one" => () -> impact(5, 1),
        "strictly between zero and one" => () -> impact(5, 1 - big"1e-30"),
        "must exactly equal represented electron plus ion mass" => () -> impact(4, 1 / 2),
        "requires its own reaction source" =>
            () -> start(;
                impact_recoil = (neutral_mass = 5, electron_fraction = 1 / 2),
                elastic_neutral = (; gas..., nσ = 1),
            ),
        "electron and ion populations" => () -> ionizing(UNIT, species[1:1]; base...),
        "ordinary Vector particle storage" => () -> ionizing(UNIT, map(viewed, species); base...),
        "opposite electron and ion charges" => () -> ionizing(UNIT, reverse(species); base...),
        "weights must be finite and positive" =>
            () -> changed(ps -> foreach(s -> s.weight[1] = 0, ps)),
        "requires neutral total charge" => () -> changed(ps -> ps[1].weight[1] = 2),
        "exact total charge neutrality" => () -> changed(ps -> ps[1].weight[1] = nextfloat(1.0)),
        "positive, unique and reservable" => () -> changed(ps -> ps[1].id[1] = 3),
        "positive, unique and reservable" => () -> changed(ps -> ps[1].id[2] = 1),
        "positive, unique and reservable" => () -> changed(ps -> ps[2].id[2] = 3),
        "positive, unique and reservable" => () -> changed(ps -> ps[1].id[1] = 0),
        "positive, unique and reservable" => () -> changed(ps -> ps[2].id[2] = typemax(UInt64)),
    )
    # Particles in any order start the new numbers above the largest one.
    st = changed(ps -> (ps[1].id .= (9, 5)))
    @test st.nextid == 10

    st, ps = started(UNIT, together(UNIT, spread(2)); base...)
    check_inputs(
        "initialize ionizing ES before use" => () -> step!(start(), species, 1),
        "already has an initial" => () -> init!(st, ps),
        "owns the original ordered populations" => () -> step!(st, species, 1),
        "requires finite dt" => () -> step!(st, ps, Inf),
        "requires nonnegative dt" => () -> step!(st, ps, -1),
        "dt must survive conversion" => () -> step!(st, ps, big"1e-400"),
    )
    st.inner.E[1][1] = NaN
    @test_throws "completed fields must be finite" step!(st, ps, 1)
    st.inner.E[1][1] = 0
    ps[1].m = 2
    @test_throws "charges and masses are fixed" step!(st, ps, 1)
end

@testset "A single electron cannot heat the elastic bath without an impulse" begin
    function change(energy)
        return function (record)
            transfer = merge(record.last_elastic, (bath_energy = energy,))
            return merge(record, (last_elastic = transfer, total_elastic = transfer))
        end
    end
    for law in ((; nσ = 1), (; inventory = 128, cross_section = 1 / 128, thermal_energy = 0))
        elastic_neutral = (; law..., velocity = (0, 0, 0), mass = 2, rng = Xoshiro(42))
        run = started(
            UNIT,
            together(UNIT, [(1 / 8,)]; speed = 0);
            neutral_inventory = 0,
            cross_section = 0,
            E_iz = 0,
            elastic_neutral,
        )
        step!(run..., 1 / 16)
        check_damage(
            run,
            "cannot come from one electron" => change(Q(1)),
            "invalid ionizing ES elastic" => change(Q(1 // 3)),
        )
    end
end

@testset "A cold comoving beam cannot transfer momentum to a prescribed gas" begin
    function beam(n, v)
        record -> begin
            transfer = (bath_energy = n * v^2 / 2, bath_momentum = (Q(0), n * v, Q(0)))
            merge(record, (last_elastic = transfer, total_elastic = transfer))
        end
    end
    for T in (Float32, Float64)
        g = FourierGrid((4,), (one(T),))
        function batch(ps, rate, u)
            gas = (nσ = rate, velocity = (0, u, 0), mass = 2, rng = Xoshiro(42))
            run = started(
                g,
                ps;
                neutral_inventory = 0,
                cross_section = 0,
                E_iz = 0,
                elastic_neutral = gas,
            )
            step!(run..., 1 / 16)
            return run
        end
        for n in (1, 8), (rate, u) in ((T(1 / 1024), 1), (nextfloat(zero(T)), 0))
            ps = together(g, spread(n); speed = 0)
            run = batch(ps, rate, u)
            @test all(iszero, ps[1].v)
            # A beam ending at rest would have started either comoving
            # with the gas or with a probability rounded to zero.
            check_damage(
                run,
                "requires a possible collision" => beam(n, Q(1)),
                "one electron velocity" => beam(n, 1 + Q(eps(T)) / 2),
            )
        end
        # The same mean drift permits real collisions at nonzero spread.
        ps = together(g, spread(2); speed = 0)
        ps[1].v[2] .= (0, 2)
        run = batch(ps, CERTAIN, 1)
        @test !iszero(run[1].elastic.last.bath_energy)
        # Every normal incident speed had positive probability at this
        # rate. A mixed beam cannot carry the alternate depth policy.
        tag = :elastic_exact_subnormal_depth_then_ionization_post_drift
        check_damage(run, "invalid elastic depth policy" => put(tag, :source_policy))
        relative = :elastic_exact_relative_depth_then_ionization_post_drift
        check_damage(run, "invalid elastic depth policy" => put(relative, :source_policy))
        saved = H._checkpoint_state(run...)
        H._restore_checkpoint_state!(run..., saved)
        @test isempty(differences(contents(H._checkpoint_state(run...)), contents(saved)))
    end
end

@testset "A cold beam retains its scattering radius on restart" begin
    for T in (Float32, Float64),
        n in (1, 8),
        law in ((; nσ = 1), (; inventory = 128, cross_section = 1 / 128, thermal_energy = 0))

        g = FourierGrid((2,), (one(T),))
        ps = together(g, spread(n); speed = 0)
        gas = (; law..., mass = 2, velocity = (0, 0, 0), rng = Xoshiro(42))
        run = started(
            g,
            ps;
            neutral_inventory = 0,
            cross_section = 0,
            E_iz = 0,
            elastic_neutral = gas,
        )
        step!(run..., T(1 / 8))
        # The changed receipt implies a unit incident speed, with enough
        # energy to explain its momentum. The centre at 1/3 and radius
        # 2/3 leave speed at least 1/3. These electrons ended at rest.
        transfer = (bath_energy = Q(n) / 2, bath_momentum = (Q(0), Q(n), Q(0)))
        change(s) = merge(s, (last_elastic = transfer, total_elastic = transfer))
        check_damage(run, "scattering radius" => change)
    end
    for T in (Float32, Float64)
        g = FourierGrid((2,), (one(T),))
        ps = together(g, spread(1); speed = 0)
        gas = (
            inventory = 128,
            cross_section = nextfloat(zero(T)),
            thermal_energy = 0,
            mass = 1,
            velocity = (0, 0, 0),
            rng = Xoshiro(42),
        )
        run = started(
            g,
            ps;
            neutral_inventory = 0,
            cross_section = 0,
            E_iz = 0,
            elastic_neutral = gas,
        )
        step!(run..., T(1 / 1024))
        # Equal masses permit a complete stop. But the cold incident
        # speed of one gives 1/8 of the smallest subnormal optical depth.
        transfer = (bath_energy = Q(1) / 2, bath_momentum = (Q(0), Q(1), Q(0)))
        change(s) = merge(s, (last_elastic = transfer, total_elastic = transfer))
        check_damage(run, "requires a possible collision" => change)
    end
end

@testset "One recoil identifies a compatible primary among coincident rows" begin
    function one_birth(speed)
        ps = together(UNIT, [(1 / 8,), (1 / 8,)]; speed = 0)
        ps[1].v[2][2] = speed
        run = started(UNIT, ps; neutral_inventory = 1, cross_section = CERTAIN, E_iz = 1 / 8)
        step!(run..., 1 / 16)
        @test run[1].last.events == 1
        H._restore_checkpoint_state!(run..., H._checkpoint_state(run...))
        return run
    end
    # Both rows match the weight and position. Only the second can have reacted.
    function no_cooling(s)
        z = Q(0)
        changed = merge(s.last, (kinetic_loss = z, recoil = (z, z, z)))
        return merge(s, (last = changed, total = changed))
    end
    check_damage(one_birth(1), "matching ordered primary" => no_cooling)
    # At high energy the stored velocity really can stay unchanged.
    @test iszero(one_birth(2.0^30)[1].last.kinetic_loss)
end

@testset "A positive area can still yield a zero reaction probability" begin
    function source(section, options)
        ps = together(UNIT, [(1 / 8,)]; speed = 0)
        ps[1].v[2][1] = 1
        return started(
            UNIT,
            ps;
            neutral_inventory = 1,
            cross_section = section,
            E_iz = 1 / 8,
            options...,
        )
    end
    for options in (
            (;),
            (neutral_velocity = (0.0, -0.25, 0.0),),
            (neutral_streams = ((fraction = 1, velocity = (0.0, -0.25, 0.0)),),),
        ),
        section in (identity, a -> table((0.0, 2.0), (a, a)))

        old = source(section(CERTAIN), options)
        tiny = section(nextfloat(0.0))
        fresh = source(tiny, options)
        foreach(run -> step!(run..., 1 / 16), (old, fresh))
        @test (old[1].last.events, fresh[1].last.events) == (1, 0)
        stale = merge(H._checkpoint_state(old...), (cross_section = tiny,))
        check_rejected(
            () -> H._restore_checkpoint_state!(fresh..., stale),
            "matching ordered primary",
            fresh...,
        )
    end
end

@testset "Ionization cannot add more than the closing field energy" begin
    species = together(UNIT, [(1 / 8,)]; speed = 0)
    species[1].v[2][1] = 1
    run = started(UNIT, species; neutral_inventory = 2, cross_section = CERTAIN, E_iz = 1 / 8)
    foreach(_ -> step!(run..., 1 / 16), 1:2)
    st = first(run)
    @test (st.last.events, st.total.events) == (1, 2)
    @test all(a -> all(iszero, a), st.inner.E)
    check_damage(
        run,
        "ionization field work exceeds" => put(Q(1), :last, :field_rounding),
        "without a change in charge" => put(Q(-1), :last, :field_rounding),
    )

    # The electron now moves along the grid. Depositing the pair also
    # changes the rounding of the density at its right stencil point.
    ps = together(UNIT, [(1 / 8,)]; speed = 0)
    ps[1].v[1][1] = 1.1
    charged = started(UNIT, ps; neutral_inventory = 2, cross_section = CERTAIN, E_iz = 1 / 8)
    step!(charged..., 1 / 16)
    function change_both(s)
        changed = merge(s.last, (field_rounding = Q(-1),))
        return merge(s, (last = changed, total = changed))
    end
    check_damage(charged, "differs from the pre-birth field" => change_both)
end
