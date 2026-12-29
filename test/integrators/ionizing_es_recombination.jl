# Electrons and ions that recombine in their cell, and the free atoms that they leave behind.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
include("support/ionizing.jl")
include("../models/support/saved_states.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

"Particles given by rows of place, velocity and weight, with the masses 1 and 4."
function rows(electrons, ions; q = 2.0^-60)
    return map([(electrons, -q, 1), (ions, q, 4)]) do (list, charge, m)
        ps = ParticleSet{1,Float64}(length(list); q = charge, m)
        for (p, (x, v, w)) in enumerate(list)
            ps.x[1][p], ps.weight[p] = x, w
            foreach(c -> ps.v[c][p] = v[c], 1:3)
        end
        ps.id .= (charge < 0 ? 0 : length(electrons)) .+ (1:length(list))
        return ps
    end
end
law(rate; more...) = (; rate, policy = :unequal_weight, rng = Xoshiro(8), more...)
diagnostics(run) = electrostatic_diagnostics(run...).recombination

# The atom keeps the momentum of the pair. Its lost energy and the binding energy are radiated.
atom(ve, vi) = (Q.(ve) .+ 4 .* Q.(vi)) ./ 5
pair_energy(ve, vi) = (sum(abs2, Q.(ve)) + 4 * sum(abs2, Q.(vi))) / 2
radiated(ve, vi) = Q(1 // 8) + pair_energy(ve, vi) - 5 * sum(abs2, atom(ve, vi)) / 2

const LAWS = (
    ("a common weight", (rate = 1 / 4, weight = 1.5, rng = Xoshiro(8)), k -> 1.5),
    ("unequal weights", law(1 / 4), k -> 0.5 + k / 64),
)

@testset "Pairs with $name recombine by rate and weight" for (name, recombination, light) in LAWS
    # One pair in each cell, and two ions in the cell of the last pair.
    n, g, dt = 30, FourierGrid((32,), (2.0,)), 1 / 32
    rng = Xoshiro(1)
    list(weight) = [((k - 0.5) / 16, Tuple(randn(rng, 3) ./ 8), weight(k)) for k = 1:n]
    electrons = list(k -> isodd(k) ? 1.5 : light(k))
    ions = list(k -> isodd(k) ? light(k) : 1.5)
    push!(ions, ((n - 0.6) / 16, (0.0, 0.1, 0.0), 1.5))
    surplus = sum(last, ions) - sum(last, electrons)
    push!(electrons, ((n + 0.5) / 16, (0.0, 0.0, 0.0), surplus))
    species = rows(electrons, ions; q = 1 / 8)
    before = moved(g, species, dt)
    options = (; cross_section = 0, E_iz = 1 / 8, neutral_inventory = 0, recombination)
    run = started(g, species; options...)
    step!(run..., dt)
    d = diagnostics(run)

    e, i = before
    draws = Xoshiro(8)
    partners(p) = p < n ? [p] : [n, n + 1]
    heavier(p) = sum(j -> max(e.weight[p], i.weight[j]), partners(p))
    happens(p) = rand(draws) < -expm1(-dt / 4 * 16 * heavier(p))
    left(s, id) = (k = findfirst(==(id), species[s].id); isnothing(k) ? 0.0 : species[s].weight[k])
    events = NTuple{2,Int}[]
    for p in filter(happens, 1:n)
        push!(events, (p, only(filter(j -> left(2, n + 1 + j) < i.weight[j], partners(p)))))
    end
    @test 5 <= length(events) <= 25
    used = [Q(min(e.weight[p], i.weight[j])) for (p, j) in events]
    for (s, ps) in enumerate(before)
        taken = zeros(Q, length(ps.id))
        foreach((event, w) -> taken[event[s]] += w, events, used)
        @test [left(s, id) for id in ps.id] == ps.weight .- taken
        @test count(>(0), ps.weight .- taken) == nparticles(species[s])
    end
    velocities = [(velocity(e, p), velocity(i, j)) for (p, j) in events]
    booked(f) = sum(w .* f(pair...) for (w, pair) in zip(used, velocities))
    @test (d.last.events, d.last.neutral) == (length(events), sum(used))
    @test d.last.removed_kinetic == booked(pair_energy)
    @test collect(d.last.neutral_momentum) == booked((ve, vi) -> 5 .* atom(ve, vi))
    @test d.last.neutral_energy == booked((ve, vi) -> 5 * sum(abs2, atom(ve, vi)) / 2)
    @test d.last.binding_release == sum(used) / 8
    @test d.last.radiation == booked(radiated)
    @test d.total == d.last
    stock = (d.products.weight, d.products.mass, d.products.momentum, d.products.energy)
    @test stock == (sum(used), 5 * sum(used), d.last.neutral_momentum, d.last.neutral_energy)
    # The field loses or gains what the missing charges take away.
    field(ps) = init_espic!(ElectrostaticPIC(g, deepcopy(ps)), deepcopy(ps)).E[1]
    stored(E) = sum(abs2, E) / 32
    old, new = stored(field(before)), stored(field(species))
    @test d.last.field_work ≈ new - old atol = 1e-12 * max(old, new)
end

const ALWAYS = law(CERTAIN; neutral_transport = :ballistic)

@testset "A recombination record must admit both the removals and the survivors" begin
    nearby = (1 / 8, (0.0, 0.0, 0.0), 1)
    distant = (7 / 8, (0.0, 0.0, 0.0), 1)
    function batch(config, rate, n = 1)
        species = rows([nearby; fill(distant, n - 1)], fill(nearby, n))
        recombination = (; config(rate)..., rng = Xoshiro(0, 1, 0, 0))
        run = started(
            UNIT,
            species;
            neutral_inventory = 0,
            cross_section = 0,
            E_iz = 0,
            recombination,
        )
        step!(run..., 1 / 16)
        return run
    end
    function reject(target, other, message)
        configuration = H._checkpoint_state(target...).configuration
        stale = (; H._checkpoint_state(other...)..., configuration)
        check_rejected(() -> H._restore_checkpoint_state!(target..., stale), message, target...)
    end
    # The depth of one unit partner is rate / 4. The first draw is zero.
    tiny = nextfloat(0.0)
    for config in
        (rate -> (; rate, weight = 1), law, rate -> law(rate; neutral_transport = :ballistic))
        hit = batch(config, CERTAIN)
        miss = batch(config, tiny)
        @test (diagnostics(hit).last.events, diagnostics(miss).last.events) == (1, 0)
        reject(miss, hit, "removal requires a positive probability")
        reject(hit, miss, "survivors require a chance")
        # Two individually escapable partners give a combined probability of one.
        @test -expm1(-20.0) < -expm1(-40.0) == 1
        reject(batch(config, 80.0, 2), batch(config, tiny, 2), "survivors require a chance")
        # Three hazards that separately round to zero can still produce a removal.
        for (rate, count) in ((3tiny, 1), (tiny, 3))
            valid = batch(config, rate, count)
            @test diagnostics(valid).last.events == 1
            H._restore_checkpoint_state!(valid..., H._checkpoint_state(valid...))
        end
    end
end

@testset "Recombination probabilities use available partners at the electron's turn" begin
    marker(x, w = 1) = (x, (0.0, 0.0, 0.0), w)
    near, other = marker(1 / 8), marker(7 / 8)
    function run(particles, config, rng, rate, intervals = (1 / 16,))
        species = deepcopy(particles)
        reverse!(species[1].id) # Electron order is independent of the numerical IDs.
        recombination = (; config(rate)..., rng)
        state = started(
            UNIT,
            species;
            neutral_inventory = 0,
            cross_section = 0,
            E_iz = 0,
            recombination,
        )
        foreach(h -> step!(state..., h), intervals)
        return state
    end
    function reject(expected, wrong, message)
        good = deepcopy(H._checkpoint_state(expected...))
        stale = (; H._checkpoint_state(wrong...)..., configuration = good.configuration)
        check_rejected(() -> H._restore_checkpoint_state!(expected..., stale), message, expected...)
        H._restore_checkpoint_state!(expected..., good)
    end
    simple(rate) = (; rate, weight = 1)
    atoms(rate) = law(rate; neutral_transport = :ballistic)
    first_zero = Xoshiro(0, 1, 0, 0)
    tiny = nextfloat(0.0)
    message = "removal requires a positive probability"
    function check_zero(particles, config, intervals = (1 / 16,))
        low = run(particles, config, first_zero, tiny, intervals)
        high = run(particles, config, first_zero, CERTAIN, intervals)
        @test diagnostics(high).total.events == 1
        reject(low, high, message)
    end
    for config in (simple, law, atoms)
        # The two unpaired ions are in different cells. Even with no recorded
        # origin the removed ion could have shared a cell with at most one.
        far = marker(5 / 8)
        particles = rows([near, far, far], [near, marker(3 / 8), other])
        check_zero(particles, config)
    end
    # The first step's duration, not the next one, controls its removal.
    check_zero(rows([near], [near]), atoms, (1 / 16, 1 / 4, 1 / 32))
    for config in (law, atoms)
        light = marker(1 / 8, 1 / 4)
        # The three hazards have weight sum 3/2. Rounding the depth erases
        # the event, although three times the maximum weight would allow it.
        particles = rows([light, other, marker(7 / 8, 1 / 4)], [light, near, light])
        check_zero(particles, config)
        # A partially consumed ion was still available to the first electron.
        # The second electron may escape if the first reacted, never vice versa.
        particles = rows([near, near], [marker(1 / 8, 1.5), marker(7 / 8, 0.5)])
        seed = first(k for k = 11:512 if begin
            draws = Xoshiro(k)
            rand(draws) > 0.65 && rand(draws) < 0.4
        end)
        certain = run(particles, config, Xoshiro(seed), CERTAIN)
        missed = run(particles, config, Xoshiro(seed), 4log(2) / 1.5)
        @test (only(certain[2][1].id), only(missed[2][1].id)) == (1, 2)
        reject(certain, missed, "survivors require a chance")
    end
end

@testset "An ion partner needs a reachable UInt64 quantile" begin
    # The first electron reacts with the light ion at draw zero. Move that
    # ion past its two competitors, keeping the surviving order intact.
    marker(x, w) = (x, (0.0, 0.0, 0.0), w)
    function source(we, wi)
        return started(
            UNIT,
            rows(we, wi);
            neutral_inventory = 0,
            cross_section = 0,
            E_iz = 0,
            recombination = (; ALWAYS..., rng = Xoshiro(0, 1, 0, 1)),
        )
    end
    message = "partner has no possible draw"
    big = prevfloat(2.0^64)
    for middle in (2047, 2048)
        small = marker(1 / 8, 1)
        run = source(
            [small, marker(7 / 8, big), marker(7 / 8, middle)],
            [small, marker(1 / 8, big), marker(1 / 8, middle)],
        )
        step!(run..., 1 / 16)
        saved = H._checkpoint_state(run...)
        @test only(saved.events).ids == (1, 4)
        move = put(rows -> rows[[2, 3, 1]], :seeds, 2)
        # At a total weight of 2^64 the very last draw reaches this ion.
        @test (Q(big) + middle + 1 == Q(2)^64) == (middle == 2047)
        if middle == 2047
            H._restore_checkpoint_state!(run..., move(saved))
            @test last(H._checkpoint_state(run...).seeds[2]).first == 4
        else
            check_damage(run, message => move)
        end
    end

    # Start in distinct cells. With every parent at the same point the
    # first hit replaces the head of the bin by the last ion. This puts
    # the light second partner after a heavy one on the second draw.
    heavy = 2.0^65
    particles = [marker(1 / 8, heavy), marker(3 / 8, 1), marker(7 / 8, heavy)]
    run = source(particles, particles)
    for _ = 1:2
        step!(run..., 1 / 16)
        saved = H._checkpoint_state(run...)
        @test length(saved.events) == 3
        colocate = put(
            origins -> [merge(deepcopy(first(origins)), (; row.ids)) for row in origins],
            :transport,
            :origins,
        )
        check_damage(run, message => colocate)
        reachable = put(rows -> rows[[1, 3, 2]], :seeds, 2)(colocate(saved))
        H._restore_checkpoint_state!(run..., reachable)
        @test length(H._checkpoint_state(run...).events) == 3
        H._restore_checkpoint_state!(run..., saved)
    end
end

@testset "A product birth needs a positive combined probability at its own step" begin
    function reuse(policy, area, n; rng = Xoshiro(0, 1, 0, 0))
        atom = (1 / 8, (0.0, 0.0, 0.0), 1)
        primary = (1 / 8, (0.0, 1.0, 0.0), 1)
        distant = (7 / 8, (0.0, 0.0, 0.0), 1)
        species = rows([fill(atom, n); primary], [fill(atom, n); distant])
        options = policy === :ballistic_residence ? (residence_budget = 16,) : (;)
        run = started(
            UNIT,
            species;
            neutral_inventory = 0,
            cross_section = area,
            E_iz = 0,
            recombination = ALWAYS,
            reuse_products = policy,
            rng,
            options...,
        )
        step!(run..., 1 / 16)
        @test diagnostics(run).last.events == n
        step!(run..., 1 / 16)
        return run
    end
    for policy in (true, :cell_local, :ballistic_residence)
        # At the larger cross section neither a Bernoulli miss nor a
        # residence clock beyond this step is possible for this primary.
        hit = reuse(policy, CERTAIN, 1; rng = Xoshiro(3))
        miss = reuse(policy, nextfloat(0.0), 1; rng = Xoshiro(3))
        @test (hit[1].last.events, miss[1].last.events) == (1, 0)
        stale = put(CERTAIN, :source, :cross_section)(H._checkpoint_state(miss...))
        check_rejected(
            () -> H._restore_checkpoint_state!(hit..., stale),
            "survivors require a chance to escape ionization",
            hit...,
        )
    end
    for policy in (true, :cell_local)
        # Each unit donor contributes one quarter of the minimum positive depth.
        area = (policy === true ? 4 : 1) * nextfloat(0.0)
        hit, miss = reuse(policy, CERTAIN, 1), reuse(policy, area, 1)
        @test (hit[1].last.events, miss[1].last.events) == (1, 0)
        stale = put(area, :source, :cross_section)(H._checkpoint_state(hit...))
        check_rejected(
            () -> H._restore_checkpoint_state!(miss..., stale),
            "birth requires a positive probability",
            miss...,
        )
        valid = reuse(policy, area, 3)
        @test valid[1].last.events == 1
        H._restore_checkpoint_state!(valid..., H._checkpoint_state(valid...))
    end
    # The residence clock uses the exact positive hazard and a zero draw.
    timed = reuse(:ballistic_residence, nextfloat(0.0), 1)
    @test timed[1].last.events == 1
    H._restore_checkpoint_state!(timed..., H._checkpoint_state(timed...))
end

@testset "A donor needs a reachable share of the combined hazard" begin
    g = FourierGrid((2,), (1.0,))
    m = 2^precision(Float64)
    # The first removal pairs the two heavier markers. The remaining
    # electron moves transversely and sees both resting atoms in its cell.
    seed = first(k for k = 1:100 if begin
        r = Xoshiro(k)
        rand(r)
        rand(r, UInt64) < UInt64(1) << 63
    end)
    rec = (; ALWAYS..., rng = Xoshiro(seed))
    for policy in (true, :cell_local, :ballistic_residence), w in (m, m - 1)
        atom = (1 / 4, (0.0, 0.0, 0.0), w)
        light = (1 / 4, (0.0, 0.0, 0.0), 1)
        far = (3 / 4, (0.0, 0.0, 0.0), 1)
        fast = (1 / 4, (0.0, 1.0, 0.0), 1)
        species = rows([atom, light, fast], [atom, light, far])
        run = started(
            g,
            species;
            neutral_inventory = 0,
            cross_section = CERTAIN,
            E_iz = 0,
            recombination = rec,
            reuse_products = policy,
            residence_budget = policy === :ballistic_residence ? 16 : nothing,
        )
        step!(run..., 1.0)
        step!(run..., 1.0)
        state = H._checkpoint_state(run...)
        @test map(e -> e.debit, state.events) == [w, 1]
        @test only(state.product_uses).product == 1
        if policy === :ballistic_residence
            # These values are inside [0,1) and retain the same donor.
            # Even an event time consistent with the draw cannot justify it.
            tiny = nextfloat(0.0)
            time = Q(-log1p(-tiny)) / (2Q(CERTAIN) * (w + 1))
            shifted = s -> merge(s, (; clock_draw = tiny, time))
            message = "impossible Xoshiro draw"
            check_damage(
                run,
                message => put(shifted, :product_uses, 1, :sample),
                message => put(tiny, :product_uses, 1, :sample, :donor_draw),
                message => put(-0.0, :product_uses, 1, :sample, :donor_draw),
            )
            continue
        end
        change = put(2, :product_uses, 1, :product)
        # The second atom needs a draw of at least w / (w + 1).
        # Only at w = m - 1 does the largest draw suffice.
        @test (Q(prevfloat(1.0)) * (w + 1) >= w) == (w == m - 1)
        if w == m
            check_damage(run, "donor has no possible draw" => change)
        else
            H._restore_checkpoint_state!(run..., change(state))
            @test only(H._checkpoint_state(run...).product_uses).product == 2
        end
    end
end

@testset "A certain reaction with an older donor needs a matching birth" begin
    for policy in (true, :cell_local, :ballistic_residence), x in (3 / 16, 1 / 8)
        options = policy === :ballistic_residence ? (residence_budget = 16,) : (;)
        nearby = (1 / 8, (0.0, 0.0, 0.0), 1)
        remote = (7 / 8, (0.0, 0.0, 0.0), 1)
        idle = (x, (0.0, 0.0, 0.0), 1)
        primary = (1 / 8, (0.0, 5 / 8, 0.0), 1)
        species = rows([nearby, nearby, idle, primary], [nearby, nearby, remote, remote])
        run = started(
            UNIT,
            species;
            neutral_inventory = 0,
            cross_section = CERTAIN,
            E_iz = 1 / 8,
            recombination = ALWAYS,
            reuse_products = policy,
            options...,
        )
        step!(run..., 1 / 16)
        step!(run..., 1 / 16)
        @test run[1].last.events == 1 && species[1].v[2][2] == 3 / 8
        # The sole birth cooled the second primary. Changing the first
        # forces another hit. Even at the same position, the first
        # primary lacks the recorded final velocity.
        check_damage(
            run,
            "survivors require a chance to escape ionization" =>
                put(1.0, :source, :inner, :species, 1, :v, 2, 1),
        )
    end
end

@testset "A spent atom was available before its recorded use" begin
    atom = (1 / 8, (0.0, 0.0, 0.0), 1)
    remote = (7 / 8, (0.0, 0.0, 0.0), 1)
    primary = (1 / 8, (0.0, 5 / 8, 0.0), 1)
    idle = (3 / 16, (0.0, 0.0, 0.0), 1)
    for policy in (true, :cell_local, :ballistic_residence), early in (true, false)
        options = policy === :ballistic_residence ? (residence_budget = 16,) : (;)
        order = early ? [atom, idle, primary] : [atom, primary, idle]
        run = started(
            UNIT,
            rows(order, [atom, remote, remote]);
            neutral_inventory = 0,
            cross_section = CERTAIN,
            E_iz = 1 / 8,
            recombination = ALWAYS,
            reuse_products = policy,
            options...,
        )
        step!(run..., 1 / 16)
        step!(run..., 1 / 16)
        @test run[1].last.events == 1
        @test iszero(electrostatic_diagnostics(run...).neutral_remaining)
        change = put(1.0, :source, :inner, :species, 1, :v, 2, early ? 1 : 2)
        if early
            check_damage(run, "survivors require a chance to escape ionization" => change)
        else
            # The same speed is possible after the sole donor is gone.
            H._restore_checkpoint_state!(run..., change(H._checkpoint_state(run...)))
        end
    end
end

@testset "One electron scatters before it recombines" begin
    run = started(
        UNIT,
        together(UNIT, spread(1));
        elastic_neutral = (mass = 4, velocity = (0, 0, 0), nσ = CERTAIN, rng = Xoshiro(9)),
        recombination = law(CERTAIN),
        neutral_inventory = 3,
        neutral_velocity = (0.5, 0.0, 0.0),
        cross_section = 0,
        E_iz = 0,
    )
    step!(run..., 1 / 16)
    d = electrostatic_diagnostics(run...)
    # The elastic bath takes the incoming electron's loss. The atom
    # receives the electron's momentum after scattering.
    velocity_after = Q.(only(run[1].recombination.events).electron_velocity)
    exchange = d.neutral_elastic.last
    @test exchange.bath_energy == (1 - sum(abs2, velocity_after)) / 2 > 0
    @test exchange.bath_momentum == (1, 0, 0) .- velocity_after
    @test d.recombination.last.neutral_momentum == (4, 0, 0) .+ velocity_after
    # The separate unreacted gas has mass 1 + 4 per neutral.
    @test d.neutral_motion.remaining.mass == 15
    @test d.neutral_motion.remaining.momentum == (15 // 2, 0, 0)
    @test d.neutral_motion.remaining.energy == 15 // 8
    step!(run..., 1 / 16)
    @test iszero(electrostatic_diagnostics(run...).neutral_elastic.last.bath_energy)
end

@testset "Unequal pairs leave their rests and free atoms" begin
    # One electron meets two ions in its cell and reacts with one of them in each step.
    electron_v, ion_v = (1 / 2, 1.0, 0.0), ((1 / 2, 0.0, 0.0), (1 / 2, 0.0, 1 / 2))
    weights = (1 / 4, 1 / 2)
    ions = [(1 / 32, ion_v[1], weights[1]), (1 / 16, ion_v[2], weights[2])]
    species = rows([(1 / 64, electron_v, 3 / 4)], ions)
    options = (; cross_section = 0, E_iz = 1 / 8, neutral_inventory = 0, recombination = ALWAYS)
    run = started(UNIT, species; options...)
    step!(run..., 1 / 16)
    electron, ion = species
    product = only(diagnostics(run).products.transport.particles)
    used = Int(product.ids[2]) - 1
    @test (product.ids[1], product.weight) == (1, weights[used])
    @test (electron.id, electron.weight) == ([1], [3 / 4 - weights[used]])
    @test (ion.id, ion.weight) == ([4 - used], [weights[3-used]])
    # All particles moved by 1/32. The atom starts at their centre of mass.
    centre = (Q(3 // 64) + 4 * (Q(1 // 32) + Q(used // 32))) / 5
    @test product.position == (centre,)
    @test collect(product.velocity) == collect(atom(electron_v, ion_v[used]))

    # A zero interval validates the remaining IDs but preserves both clocks,
    # the earlier reaction and every source stream.
    before = saved_state(run...)
    st = run[1]
    st.busy[] = true
    try
        @test_throws "already has an active operation" step!(run..., 0)
        @test st.busy[]
    finally
        st.busy[] = false
    end
    electron.id[1] = product.ids[2]
    @test_throws "partial recombination live IDs" step!(run..., 0)
    electron.id[1] = product.ids[1]
    @test step!(run..., 0) === st
    @test isempty(differences(saved_state(run...), before))

    step!(run..., 1 / 16)
    d = diagnostics(run)
    @test isempty(electron.id) && isempty(ion.id) && d.total.neutral == 3 // 4
    older, newer = d.products.transport.particles
    @test older.position == (centre + 1 // 32,)
    @test (older.birth_step, newer.birth_step) == (1, 2)
    @test d.total.radiation == sum(k -> Q(weights[k]) * radiated(electron_v, ion_v[k]), 1:2)
end

# A pair recombines at x = 1/8 in the first step. Its atom crosses the cells 1, 2 and 3 in the
# second step and ends in cell 3. Lone electrons wait in cell `cell`, and their ions in a cell that
# the first pair never enters.
function reusing(policy, cell; donor = 2.0, waiting = 1, budget = 16, cross_section = CERTAIN)
    moving, still, place = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), c -> (2c - 1) / 8
    electrons, ions = map([(cell, still), (cell == 4 ? 2 : 4, (0.0, 0.0, 0.0))]) do (home, v)
        return [(5 / 8, moving, donor); fill((place(home), v, 1.0), waiting)]
    end
    return started(
        UNIT,
        rows(electrons, ions);
        neutral_inventory = 0,
        E_iz = 1 / 8,
        cross_section,
        recombination = deepcopy(ALWAYS),
        reuse_products = policy,
        residence_budget = policy === :ballistic_residence ? budget : nothing,
    )
end

@testset "A quiet residence batch still visits each donor interval" begin
    # The atom starts at 1/8 and moves at unit speed. An electron in
    # cell four cannot see its first three cell visits over a half step.
    for (steps, section, allowed) in (
        ((1 / 2,), 1 / 1024, false),
        ((1 / 2, 1 / 16), 1 / 1024, false),
        # Within one duration run the visits number 2, 3 and 2.
        ((11 / 32, 11 / 32, 11 / 32), 1 / 1024, false),
        ((1 / 4,), 1 / 1024, true),
        ((1 / 8, 1 / 2), 1 / 1024, true),
        ((1 / 2,), 0, true),
    )
        source, target = map((3, 2)) do budget
            reusing(:ballistic_residence, 4; budget, cross_section = section)
        end
        step!(source..., 1 / 2)
        foreach(h -> step!(source..., h), steps)
        @test first(source).total.events == 0
        data = (; H._checkpoint_state(source...)..., residence_budget = 2)
        restore() = H._restore_checkpoint_state!(target..., data)
        if allowed
            restore()
            @test first(source).step == first(target).step
        else
            check_rejected(restore, "segment budget exhausted", target...)
        end
    end

    # Two atoms move in parallel. Each visits 2, 3, then 2 cells in
    # the quiet interval. A budget of five fails only in the middle.
    function parallel_atoms(budget)
        moving = (1.0, 0.0, 0.0)
        still = (0.0, 0.0, 0.0)
        atoms = [(5 / 8, moving, 2.0), (7 / 8, moving, 2.0)]
        return started(
            UNIT,
            rows([atoms; (7 / 8, still, 1.0)], [atoms; (5 / 8, still, 1.0)]);
            neutral_inventory = 0,
            E_iz = 1 / 8,
            cross_section = 1 / 1024,
            recombination = deepcopy(ALWAYS),
            reuse_products = :ballistic_residence,
            residence_budget = budget,
        )
    end
    source, target = parallel_atoms(6), parallel_atoms(5)
    for run in (source, target)
        step!(run..., 1 / 2)
        @test first(run).recombination.last.events == 2
        step!(run..., 11 / 32)
    end
    check_rejected(() -> step!(target..., 11 / 32), "segment budget exhausted", target...)
    foreach(_ -> step!(source..., 11 / 32), 1:2)
    stale = (; H._checkpoint_state(source...)..., residence_budget = 5)
    check_rejected(
        () -> H._restore_checkpoint_state!(target..., stale),
        "segment budget exhausted",
        target...,
    )
end

@testset "Residence peaks after each donor has crossed separately" begin
    function staggered(budget, period)
        # At birth both atoms are half a cell plus 1/(2*period)
        # inside their respective cells. They cross 3 and 5 faces per
        # period, just before the midpoint for the first joint crossing.
        atoms = map([3, 5], [0, 1]) do p, cell
            x = (cell + 1 / 2 + (1 / 2 - p) / period) / 4
            (x, (p / period, 0.0, 0.0), 2.0)
        end
        still = (0.0, 0.0, 0.0)
        return started(
            UNIT,
            rows([atoms; (7 / 8, still, 1.0)], [atoms; (5 / 8, still, 1.0)]);
            neutral_inventory = 0,
            E_iz = 1,
            cross_section = 1 / 1024,
            recombination = deepcopy(ALWAYS),
            reuse_products = :ballistic_residence,
            residence_budget = budget,
        )
    end

    # The five quiet steps cost 3, 3, 3, 4, 2 intervals.
    message = "segment budget exhausted"
    run, limited = staggered(4, 8), staggered(3, 8)
    for sim in (run, limited)
        foreach(_ -> step!(sim..., 1 / 4), 1:4)
        @test first(sim).recombination.total.events == 2
    end
    check_rejected(() -> step!(limited..., 1 / 4), message, limited...)
    foreach(_ -> step!(run..., 1 / 4), 1:2)
    data = (; H._checkpoint_state(run...)..., residence_budget = 3)
    check_rejected(() -> H._restore_checkpoint_state!(limited..., data), message, limited...)

    # Extend the quiet clock up to the step before the first joint
    # crossing. Restore and try that step with the live solver too.
    period = 1 << 40
    long = staggered(3, period)
    foreach(_ -> step!(long..., 1 / 4), 1:2)
    state = H._checkpoint_state(long...)
    function at(count)
        source = (; state.source..., time = count / 4, step = count)
        intervals = [(dt = 1 / 4, count = count)]
        transport = (; state.transport..., elapsed = Q(count) / 4, intervals)
        return (; state..., source, transport)
    end
    H._restore_checkpoint_state!(long..., at(period ÷ 2))
    check_rejected(() -> step!(long..., 1 / 4), message, long...)
    late = at(period ÷ 2 + 2)
    check_rejected(() -> H._restore_checkpoint_state!(long..., late), message, long...)
end

@testset "Face coincidences within and between donors" begin
    n = 1 << 40
    function crosses(atoms, limit, steps = n)
        windows = H._IonizingESResidenceWindow[]
        base = big(0)
        for (x, v) in atoms
            cells = map(_ -> 4, x)
            widths = map(_ -> Q(1), x)
            base += H._ionizing_es_residence_crossings!(
                windows,
                cells,
                Q.(x),
                Q.(v),
                widths,
                Q(1),
                steps,
            )
        end
        return H._ionizing_es_residence_excess(windows, steps, limit - base)
    end
    p = (n ÷ 4 + 1) // n
    x = 1 // (2n)
    # Three simultaneous face hits on one trajectory change cell once.
    diagonal = ((x, x, 1 - x), (p, p, -p))
    @test !crosses([diagonal], 1)
    @test crosses([diagonal, diagonal], 1)
    # Complementary displacements and phases share no interior wrap.
    @test !crosses([((x,), (p,)), ((1 - x,), (1 - p,))], 1)
    @test crosses([((x,), (p,)), ((1 - x - 1 // n,), (1 - p,))], 1)
    # The two slowest atoms require the last step for a common hit.
    # At that step every faster donor crosses too.
    for (period, last) in ((512, 3), (n + 1, 66))
        donors = [((1 // (2period),), (a // period,)) for a = 2:last]
        @test !crosses(donors, last - 2, period - 1)
        @test crosses(donors, last - 2, period)
    end
end

@testset "A co-moving atom needs neither a clock draw nor an exact event search" begin
    st, particles = reusing(:ballistic_residence, 2)
    step!(st, particles, 1 / 2)
    batch = H._ionizing_es_residence_open(st, st.product_stock, first(particles), 1 / 2)
    cell = only(batch.cells.primary)
    @test !isempty(batch.cells.stays[cell])
    draws = Xoshiro(17)
    before = copy(draws)
    # The atom moves along x at unit speed. The relative kinetic energy
    # of a co-moving electron is below the binding energy of 1/8.
    choice = H._ionizing_es_residence_choice(batch, (1.0, 0.0, 0.0), cell, draws)
    @test choice.certain && !choice.reacts && !choice.drawn
    @test rand(draws, 3) == rand(before, 3)
end

@testset "Electrons ionize the free atoms near them, $policy" for (policy, exposures) in (
    # The density of the atoms at the electron times the time that they stay.
    (true, Dict(1 => 1, 2 => 1, 3 => 1, 4 => 1)),
    (:cell_local, Dict(3 => 4)),
    (:ballistic_residence, Dict(1 => 1, 2 => 2, 3 => 1)),
)
    for cell = 2:4, side in (-1, 1)
        exposure = get(exposures, cell, 0)
        # The first random number decides at this area, because the relative speed is sqrt(2).
        limit = -log1p(-rand(Xoshiro(3))) / (sqrt(2) * max(exposure, 1))
        cross_section = iszero(exposure) ? CERTAIN : limit * (1 + side * 1e-9)
        run = reusing(policy, cell; cross_section)
        step!(run..., 1 / 2)
        d = electrostatic_diagnostics(run...)
        @test (d.recombination.last.events, d.neutral_remaining) == (1, 2)
        @test d.total_ionization.events == 0
        step!(run..., 1 / 2)
        d = electrostatic_diagnostics(run...)
        hit = exposure > 0 && side > 0
        @testset let cell = cell, side = side
            @test (d.last_ionization.events, d.neutral_remaining) == (hit, 2 - hit)
        end
        hit || continue
        electrons, ions = run[2]
        @test velocity(electrons, 2) == velocity(ions, 2) == [1, 0, 0]
        @test electrons.x[1][2] == ions.x[1][2] == (2cell - 1) / 8
        # The electron lost the binding energy in the frame of the atom, where it had one.
        @test sum(abs2, velocity(electrons, 1) .- [1, 0, 0]) / 2 ≈ 7 / 8 atol = 8eps()
        reuse = d.neutral_product_reuse
        @test reuse.ionized_weight == 1 && reuse.bath_work == reuse.last_bath_work
        @test abs(reuse.last_bath_work + velocity(electrons, 1)[1]) <= eps()
        lost = Q(1 // 2) - sum(abs2, velocity(electrons, 1)) / 2
        @test abs(reuse.last_primary_lab_loss - lost) <= eps()
        @test get(reuse, :policy, true) == policy
        # One atom of the weight 1 and the mass 5 is left with the velocity of the pair.
        (; weight, mass, momentum, energy, thermal_energy) = d.recombination.products
        @test (weight, mass, momentum) == (1, 5, (5, 0, 0))
        @test (energy, thermal_energy) == (5 // 2, 0)
    end
    run = reusing(policy, 3; donor = 1.0)
    foreach(_ -> step!(run..., 1 / 2), 1:2)
    (; weight, mass, momentum, energy) = diagnostics(run).products
    @test (weight, mass, momentum, energy) == (0, 0, (0, 0, 0), 0)
end

@testset "Electrons use up an atom one after another" begin
    for policy in (true, :cell_local, :ballistic_residence)
        run = reusing(policy, 3; waiting = 3)
        foreach(_ -> step!(run..., 1 / 2), 1:2)
        d = electrostatic_diagnostics(run...)
        @test (d.last_ionization.events, d.neutral_remaining) == (2, 0)
        # The atom has the weight of two electrons, so the third one keeps its velocity. The tiny
        # charges change it by less than 1e-15.
        change(p) = maximum(abs, velocity(run[2][1], p) .- [0, 1, 0])
        kept = [change(p) < 1e-15 for p = 1:3]
        @test kept == [false, false, true]
    end
end

@testset "Atoms at the edges of cells" begin
    rest, along = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)
    # An atom at rest between the cells 2 and 3 belongs to cell 3. Another electron spends the
    # first step two cells away and the second one in the middle of the `cell`. Its ion stays in
    # a cell where no electron ever is.
    for policy in (:cell_local, :ballistic_residence), cell = 2:3
        electrons = [(1 / 2, rest, 2.0), ((2cell - 1) / 8, along, 1.0)]
        ions = [(1 / 2, rest, 2.0), (cell == 3 ? 7 / 8 : 1 / 8, rest, 1.0)]
        run = started(
            UNIT,
            rows(electrons, ions);
            neutral_inventory = 0,
            E_iz = 1 / 8,
            cross_section = CERTAIN,
            recombination = deepcopy(ALWAYS),
            reuse_products = policy,
            residence_budget = policy === :ballistic_residence ? 16 : nothing,
        )
        foreach(_ -> step!(run..., 1 / 2), 1:2)
        @test electrostatic_diagnostics(run...).total_ionization.events == (cell == 3)
    end
    # The last number below the length lies in the first cell, because its quotient with the
    # cell width rounds to 3. The atom then starts between its image near 0 and the ion.
    g, edge = FourierGrid((3,), (1.0,)), prevfloat(1.0)
    pair = rows([(edge, rest, 1.0)], [(1 / 8, rest, 1.0)])
    options = (; cross_section = 0, E_iz = 1 / 8, neutral_inventory = 0, recombination = ALWAYS)
    run = started(g, pair; deepcopy(options)...)
    step!(run..., 1 / 2)
    atom = only(diagnostics(run).products.transport.particles)
    @test atom.position == ((Q(edge) - 1 + 4 * Q(1 // 8)) / 5,)
end

@testset "Two atoms compete by weight and speed" begin
    draws = Xoshiro(3)
    clock, choice = rand(draws), rand(draws)
    # In the second step the fast atom is in the cell of the electron from 1/8 to 3/8, and the
    # slow one always. The electron reacts at the time 1/4.
    fast, slow, slow_weight = sqrt(2), sqrt(17) / 4, 1024.0
    for side in (-1, 1)
        fast_weight = slow_weight * slow / fast * choice / (1 - choice) * (1 + side * 1e-9)
        exposure = 4 * (slow_weight * slow / 4 + fast_weight * fast / 8)
        atoms = [(5 / 8, (1.0, 0.0, 0.0), fast_weight)]
        push!(atoms, (1 / 4, (1 / 4, 0.0, 0.0), slow_weight))
        electrons = [atoms; (3 / 8, (0.0, 1.0, 0.0), 1.0)]
        ions = [atoms; (7 / 8, (0.0, 0.0, 0.0), 1.0)]
        run = started(
            UNIT,
            rows(electrons, ions);
            neutral_inventory = 0,
            E_iz = 1 / 8,
            cross_section = -log1p(-clock) / exposure,
            recombination = deepcopy(ALWAYS),
            reuse_products = :ballistic_residence,
            residence_budget = 16,
        )
        foreach(_ -> step!(run..., 1 / 2), 1:2)
        @test velocity(run[2][2], 2) == [side > 0 ? 1 : 1 / 4, 0, 0]
    end
end

@testset "Atoms that are used up or cross too many cells stop the step" begin
    for policy in (true, :cell_local, :ballistic_residence)
        run = reusing(policy, 3; donor = 1 / 2)
        step!(run..., 1 / 2)
        check_rejected(() -> step!(run..., 1 / 2), "exceeds the remaining neutral", run...)
    end
    run = reusing(:ballistic_residence, 3; budget = 2)
    step!(run..., 1 / 2)
    check_rejected(() -> step!(run..., 1 / 2), "segment budget exhausted", run...)
end

@testset "Recombined atoms retain the order of their primary electrons" begin
    # The two atoms have equal hazards but opposite transverse velocities.
    # Switching both histories together would switch the next ion's velocity.
    function donors()
        pairs = [(1 / 8, (0, 1, 0), 1), (3 / 8, (0, -1, 0), 1)]
        species = rows([pairs; (5 / 8, (0, 0, 2), 1)], [pairs; (7 / 8, (0, 0, 0), 1)])
        species[1].id .= (9, 2, 3) # Storage order differs from numeric ID order.
        return started(
            UNIT,
            species;
            neutral_inventory = 0,
            cross_section = CERTAIN,
            E_iz = 1 / 8,
            recombination = deepcopy(ALWAYS),
            reuse_products = true,
        )
    end
    function swap_donors(record)
        reverse!(record.events)
        reverse!(record.transport.origins)
        return record
    end
    advance(st, ps) = step!(st, ps, 1 / 8)
    message = "events violate electron order"
    check_restart(donors, advance; refused = [message => swap_donors])

    # The first row disappears. Two unequal residuals remain in their
    # original order and each finds a second partner on the next step.
    function compacted()
        still = (0, 0, 0)
        electrons = [(1 / 8, still, 1), (3 / 8, still, 3), (5 / 8, still, 2)]
        ions = [(1 / 8, still, 1), (3 / 8, still, 1), (3 / 8, still, 2)]
        append!(ions, fill((5 / 8, still, 1), 2))
        species = rows(electrons, ions)
        species[1].id .= (9, 2, 1)
        run = started(
            UNIT,
            species;
            neutral_inventory = 0,
            cross_section = 0,
            E_iz = 1 / 8,
            recombination = law(CERTAIN),
        )
        advance(run...)
        @test species[1].id == [2, 1]
        return run
    end
    function swap_last(record)
        @test first.(getfield.(record.events, :ids)) == [9, 2, 1, 2, 1]
        reverse!(record.events, 4, 5)
        return record
    end
    check_restart(compacted, advance; refused = [message => swap_last])
end

@testset "A retired common-weight ID cannot replace a live seed" begin
    function setup()
        seed(x) = (x, (0, 0, 0), 1)
        ps = rows([seed(1 / 8), seed(3 / 8)], [seed(1 / 8), seed(5 / 8)])
        return started(
            UNIT,
            ps;
            neutral_inventory = 0,
            cross_section = 0,
            E_iz = 0,
            recombination = (rate = CERTAIN, weight = 1, rng = Xoshiro(8)),
        )
    end
    source = setup()
    step!(source..., 1 / 128)
    saved = H._checkpoint_state(source...)
    for s = 1:2
        st, ps = setup()
        H._restore_checkpoint_state!(st, ps, saved)
        keep = only(ps[s].id)
        ps[s].id[1] = only(st.recombination.events).ids[s]
        @test_throws "live IDs changed" electrostatic_diagnostics(st, ps)
        @test_throws "live IDs changed" step!(st, ps, 0)
        @test_throws "live IDs changed" step!(st, ps, 1 / 128)
        ps[s].id[1] = keep
        @test isempty(differences(contents(H._checkpoint_state(st, ps)), contents(saved)))
        ps[s].id = st.recombination.inventory[s]
        @test_throws "independent storage" step!(st, ps, 1 / 128)
    end
end

@testset "Dense and sparse common-weight IDs use the same partition rules" begin
    # The last represented ID lies on either side of a word boundary.
    for last in (63, 64, 65, 96, 97)
        ids = H._ionizing_es_id_table(UInt64(last + 1), 3)
        @test (ids isa BitVector) == (last <= 96)
        for i in (last, 1, last - 1, 2)
            @test H._ionizing_es_new_id!(ids, UInt64(i))
            @test !H._ionizing_es_new_id!(ids, UInt64(i))
        end
    end
    @test isempty(H._ionizing_es_id_table(UInt64(1), 0))
    @test H._ionizing_es_id_table(typemax(UInt64), 1) isa Set{UInt64}
    for high in (UInt64(4), typemax(UInt64) - UInt64(8))
        function compact()
            seed(x) = (x, (0, 0, 0), 1)
            ps = rows([seed(1 / 8), seed(3 / 8)], [seed(1 / 8), seed(5 / 8)])
            ps[2].id[2] = high
            run = started(
                UNIT,
                ps;
                neutral_inventory = 0,
                cross_section = 0,
                E_iz = 0,
                recombination = (rate = CERTAIN, weight = 1, rng = Xoshiro(8)),
            )
            step!(run..., 1 / 128)
            @test run[2][2].id == [high]
            @test run[1].nextid == high + UInt64(1)
            return run
        end
        function reuse(record)
            record.source.inner.species[1].id[1] = only(record.events).ids[1]
            return record
        end
        check_restart(
            compact,
            (st, ps) -> step!(st, ps, 1 / 128);
            refused = ["globally unique" => reuse],
        )
    end
end

@testset "Common-weight survivors keep seed rows ahead of ordered births" begin
    function born()
        species = together(UNIT, spread(2); speed = 0)
        species[1].id .= (4, 2)
        species[2].id .= (3, 1)
        species[1].v[2] .= 2
        run = started(
            UNIT,
            species;
            neutral_inventory = 2,
            cross_section = CERTAIN,
            E_iz = 1 / 8,
            recombination = (rate = 2.0^-120, weight = 1, rng = Xoshiro(8)),
        )
        step!(run..., 1 / 8)
        return run
    end
    # After the second interval both births are older than the latest batch.
    # Reversing rows leaves the charge, weight and set of live IDs unchanged.
    function swap(record, s, start)
        ps = record.source.inner.species[s]
        for a in (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
            reverse!(a, start, start + 1)
        end
        return record
    end
    message = "survivors violate birth order"
    refused = [message => record -> swap(record, s, k) for s = 1:2 for k = 2:3]
    check_restart(born, (st, ps) -> step!(st, ps, 1 / 8); refused)
end

@testset "Common-weight removals need older births and follow electron order" begin
    function born()
        # Each seed electron starts two cells from the seed ions. The
        # only ions it can remove in step two were born in step one.
        electrons = [(x, (0, 1, 0), 1) for x in (1 / 16, 5 / 16)]
        ions = [(x, (0, 0, 0), 1) for x in (9 / 16, 13 / 16)]
        species = rows(electrons, ions)
        species[1].id .= (2, 1) # Keep unsorted seed IDs admissible.
        run = started(
            UNIT,
            species;
            neutral_inventory = 2,
            cross_section = CERTAIN,
            E_iz = 1 / 8,
            recombination = (rate = CERTAIN, weight = 1, rng = Xoshiro(8)),
        )
        step!(run..., 1 / 16)
        return run
    end
    advance(st, ps) = step!(st, ps, 1 / 16)
    function birth_first(record)
        # Exchange a survivor and a removed seed. The partition still
        # covers all IDs but the removed electron 5 now precedes seed 1.
        changed = put(UInt64(2), :source, :inner, :species, 1, :id, 1)(record)
        return put(UInt64(5), :events, 1, :ids, 1)(changed)
    end
    history = born()
    empty_batch = history[1].recombination.last
    message = "needs births before their removal"
    function no_primaries(record)
        # Removing just the seeds in step one would leave no electrons
        # to make the two pairs, even though all removed IDs existed.
        record.source.inner.species[2].id .= (6, 8)
        for k = 1:2
            event = record.events[k]
            ids = (event.ids[1], UInt64(2 + k))
            record.events[k] = (; event..., ids)
        end
        return (; record..., last = empty_batch)
    end
    check_restart(
        born,
        advance;
        refused = [
            message => put(empty_batch, :last),
            message => no_primaries,
            "events violate electron order" => birth_first,
        ],
    )
    advance(history...)
    @test getfield.(history[1].recombination.events, :ids) == [(2, 6), (1, 8)]
    @test history[2][1].id == [5, 7]
    advance(history...)
    # The first two steps cannot accommodate two separate batches of
    # removals if both need a newborn. The third step has no removals.
    @test (history[1].step, history[1].recombination.last.events) == (3, 0)
    check_damage(history, message => birth_first)
end

@testset "A run with recombination continues from a file" begin
    function source(recombination; weight = 1 .+ (1:16) ./ 16, options...)
        settings = (; neutral_inventory = 64, cross_section = 1 / 8, E_iz = 1 / 8, recombination)
        return function ()
            species = together(UNIT, spread(16); weight)
            return started(UNIT, species; deepcopy((; settings..., options...))...)
        end
    end
    common = (rate = 1 / 2, weight = 1, rng = Xoshiro(8))
    check_sources(
        9 => source(common; weight = 1),
        10 => source(law(1 / 2)),
        11 => source(law(1 / 2; neutral_transport = :ballistic));
        dt = 1 / 8,
    )
    streams = ((fraction = 1, velocity = (0, 1, 0)), (fraction = 3, velocity = (0, 0, 1)))
    still = (mass = 5, velocity = (0, 0, 0), nσ = 1, rng = Xoshiro(9))
    check_sources(
        9 => source(common; weight = 1, elastic_neutral = still),
        10 => source(law(1 / 2); neutral_streams = streams, elastic_neutral = still);
        dt = 1 / 8,
    )
    run = source(law(1 / 2))()
    foreach(_ -> step!(run..., 1 / 8), 1:2)
    @test allunique(birth.step for birth in H._checkpoint_state(run...).births[[1, end]])
    check_damage(run, "birth order or represented weight differs" => put(reverse, :births))
    # Only one of two electrons has unit weight. A second unit birth in the
    # first step is impossible even though the total number of primaries fits.
    seeds = together(UNIT, spread(2); speed = 0, weight = [1, 2])
    seeds[1].v[2][1] = 2
    run = started(
        UNIT,
        seeds;
        neutral_inventory = 2,
        cross_section = CERTAIN,
        E_iz = 1 / 8,
        recombination = law(2.0^-120),
    )
    foreach(_ -> step!(run..., 1 / 8), 1:3)
    births = run[1].recombination.births
    @test getfield.(births, :step) == [1, 2]
    message = "birth lacks an available primary of its weight"
    check_damage(run, message => put(1, :births, 2, :step))
    births[2] = births[1]
    in_directory() do directory
        file = joinpath(directory, "state")
        write(file, "previous")
        @test_throws message save_checkpoint(file, run...)
        @test read(file, String) == "previous"
        @test_throws message archive_run(file, run...; rng_seed = 3)
        @test read(file, String) == "previous"
    end
    seeds = together(UNIT, spread(2); speed = 0, weight = [1, 2])
    seeds[1].v[2] .= 2
    run = started(
        UNIT,
        seeds;
        neutral_inventory = 3,
        cross_section = CERTAIN,
        E_iz = 1 / 8,
        recombination = law(2.0^-120),
    )
    foreach(_ -> step!(run..., 1 / 8), 1:2)
    function reversed_weights(state)
        record = deepcopy(state)
        reverse!(record.births)
        for ps in record.source.inner.species
            reverse!(ps.weight, 3, 4)
        end
        return record
    end
    check_damage(run, "birth weights lack ordered primaries" => reversed_weights)
    check_sources(
        12 => () -> reusing(true, 3),
        13 => () -> reusing(:cell_local, 3),
        14 => () -> reusing(:ballistic_residence, 3; waiting = 2);
        dt = 1 / 2,
    )
    # The old policy exposed the opening weight to every electron in the batch.
    run = reusing(true, 3)
    foreach(_ -> step!(run..., 1 / 2), 1:2)
    old = put(:ballistic_neutral_product_reuse, :source_policy)
    check_damage(
        run,
        "unsupported ionizing ES recombination checkpoint" => old,
        "matching ordered primary" => put(raise, :source, :inner, :species, 1, :v, 1, 1),
    )
    # A changed donor index preserves the total stock, but cannot pass a replay. Both
    # writers must check it before replacing the last good file.
    uses = run[1].product_stock.uses
    uses[1] = merge(only(uses), (product = 0,))
    message = "used a product before it was available"
    @test_throws message H._checkpoint_state(run...)
    in_directory() do directory
        file = joinpath(directory, "state")
        write(file, "previous")
        @test_throws message save_checkpoint(file, run...)
        @test read(file, String) == "previous"
        @test_throws message archive_run(file, run...; rng_seed = 3)
        @test read(file, String) == "previous"
    end
    # The birth places of the atoms follow from all earlier steps.
    for policy in (:cell_local, :ballistic_residence)
        run, other = reusing(policy, 3), reusing(policy, 3)
        foreach(dt -> step!(run..., dt), (1 / 2, 1 / 2, 1 / 4))
        @test electrostatic_diagnostics(run...).recombination.last.events > 0
        H._restore_checkpoint_state!(other..., H._checkpoint_state(run...))
        @test isempty(differences(saved_state(other...), saved_state(run...)))
    end
end

@testset "Scalar reaction streams stay distinct through restart" begin
    with_split(rng, word) = Xoshiro(rng.s0, rng.s1, rng.s2, rng.s3, word)
    primary = Xoshiro(3)
    duplicate = with_split(primary, ~primary.s4)
    @test primary != duplicate && rand(copy(primary)) == rand(copy(duplicate))
    function channels(ion, rec; elastic_neutral = nothing)
        return started(
            UNIT,
            together(UNIT, [(1 / 8,)]; speed = 0);
            neutral_inventory = 0,
            cross_section = 0,
            E_iz = 1 / 8,
            rng = ion,
            elastic_neutral,
            recombination = (rate = 1, weight = 1, rng = rec),
        )
    end
    message = "distinct RNG starting state"
    @test_throws message channels(primary, duplicate)
    elastic = (mass = 4, velocity = (0, 0, 0), nσ = 1, rng = primary)
    @test_throws message channels(Xoshiro(8), duplicate; elastic_neutral = elastic)

    # Equal fifth words are fine for distinct scalar streams.
    fresh() = channels(primary, with_split(Xoshiro(8), primary.s4))
    changed(s) = merge(s, (rng = with_split(s.source.rng, ~s.source.rng.s4),))
    check_restart(fresh, (st, ps) -> step!(st, ps, 1 / 8); refused = [message => changed])
    st, ps = fresh()
    copy!(st.recombination.rng, duplicate)
    @test_throws message step!(st, ps, 0)
    @test_throws message electrostatic_diagnostics(st, ps)

    # One recombination draw and no ionization draws would bring the
    # channels into the same state. The entire trial step must roll back.
    leading = copy(primary)
    rand(leading)
    trial = channels(leading, primary)
    check_rejected(() -> step!(trial..., 1 / 8), message, trial...)
end

@testset "Invalid recombination is refused" begin
    species = together(UNIT, spread(2))
    base = (; neutral_inventory = 0, cross_section = 1, E_iz = 1)
    start(recombination; options...) = ionizing(UNIT, species; base..., recombination, options...)
    reuse(policy, recombination = ALWAYS; options...) =
        start(recombination; reuse_products = policy, options...)
    check_inputs(
        "requires a rate and an independent Xoshiro" => () -> start((; rate = 1)),
        "requires (rate, weight, rng)" => () -> start((rate = 1, rng = Xoshiro(8))),
        "requires (rate, weight, rng)" => () -> start(law(1; neutral_transport = :fluid)),
        "recombination rate must be finite" => () -> start(law(0)),
        "marker weight must be finite" => () -> start((rate = 1, weight = 0, rng = Xoshiro(8))),
        "distinct RNG starting state" => () -> start((; law(1)..., rng = Xoshiro(3))),
        "unsupported neutral product reuse" => () -> reuse(:all),
        "requires ballistic unequal-weight" => () -> reuse(true, law(1)),
        "product-only ionization stock" => () -> reuse(true; neutral_inventory = 1),
        "positive bounded residence_budget" => () -> reuse(:ballistic_residence),
        "requires ballistic residence" => () -> reuse(true; residence_budget = 4),
        "marker weight" => () -> start((rate = 1, weight = 2, rng = Xoshiro(8))),
    )
    # The rest of the heavier particle must be a number of the working precision.
    still, light = (0, 0, 0), 2.0^-60
    electrons, ions = [(1 / 8, still, 1.0), (1 / 2, still, light)], [(1 / 8, still, light)]
    pair = rows(electrons, [ions; (1 / 2, still, 1.0)])
    run = started(UNIT, pair; base..., recombination = law(CERTAIN))
    check_rejected(() -> step!(run..., 1), "residual weight must be exactly", run...)
end

@testset "Ballistic products identify the field before a removal" begin
    still = (0, 0, 0)
    for x in (1 / 8, 3 / 16)
        species = rows([(1 / 8, still, 1)], [(x, still, 1)])
        run = started(
            UNIT,
            species;
            neutral_inventory = 0,
            cross_section = 0,
            E_iz = 1 / 8,
            recombination = deepcopy(ALWAYS),
        )
        step!(run..., 1 / 8)
        @test all(isempty(ps.id) for ps in species)
        @test iszero(diagnostics(run).last.field_work) == (x == 1 / 8)
        H._restore_checkpoint_state!(run..., H._checkpoint_state(run...))
        function fabricate(record)
            receipt = merge(record.last, (field_work = Q(-1),))
            return merge(record, (last = receipt, total = receipt))
        end
        check_damage(run, "recombination field work" => fabricate)
    end
end

@testset "The only recombination fixes the total field work" begin
    for recombination in (
        (rate = 1, weight = 1, rng = Xoshiro(12)),
        (rate = 1, policy = :unequal_weight, rng = Xoshiro(12)),
    )
        run = started(
            UNIT,
            together(UNIT, [(1 / 8,)]; speed = 0);
            cross_section = 0,
            neutral_inventory = 0,
            E_iz = 1 / 8,
            recombination,
        )
        step!(run..., 1 / 64)
        step!(run..., 1.0)
        receipt = diagnostics(run)
        @test receipt.last.events == receipt.total.events == 1
        check_damage(run, "no earlier removals" => put(Q(100), :total, :field_work))
    end
end

@testset "A recombination fixes the velocity before a single ionization" begin
    still = (0, 0, 0)
    electrons = [(1 / 8, still, 1), (5 / 8, (0, 5, 0), 2)]
    ions = [(1 / 8, still, 2), (5 / 8, still, 1)]
    run = started(
        UNIT,
        rows(electrons, ions);
        neutral_inventory = 1,
        cross_section = table((0, 1), (CERTAIN, CERTAIN)),
        E_iz = 12,
        recombination = deepcopy(ALWAYS),
    )
    step!(run..., 1 / 16)
    @test run[2][1].v[2][1] == 1
    # Both 5 to 1 and 7 to 5 cost 12. The removal records 5 as the
    # incoming speed, so an unchanged 5 cannot match the second recoil.
    function switch_speed(record)
        saved = deepcopy(record)
        saved.source.inner.species[1].v[2][1] = 5
        receipt = merge(saved.source.last, (recoil = (Q(0), Q(2), Q(0)),))
        source = merge(saved.source, (last = receipt, total = receipt))
        return merge(saved, (; source))
    end
    check_damage(run, "matching ordered primary" => switch_speed)
end

@testset "Partial removals can determine the whole ionization receipt" begin
    still = (0, 0, 0)
    electrons = [((2j - 1) / 8, isodd(j) ? still : (0, 5, 0), isodd(j) ? 1 : 2) for j = 1:4]
    ions = [((2j - 1) / 8, still, isodd(j) ? 2 : 1) for j = 1:4]
    model = started(
        UNIT,
        rows(electrons, ions);
        neutral_inventory = 8,
        cross_section = CERTAIN,
        E_iz = 12,
        recombination = deepcopy(ALWAYS),
    )
    step!(model..., 1 / 16)
    # Both remaining electrons have unit weight and cool from 5 to 1.
    report = model[1].last
    @test (report.events, report.kinetic_loss, report.recoil) == (2, 24, (0, 8, 0))
    H._restore_checkpoint_state!(model..., H._checkpoint_state(model...))
    function edit(change)
        return function (record)
            bad = merge(record.source.last, change)
            source = merge(record.source, (last = bad, total = bad))
            return merge(record, (; source))
        end
    end
    message = "loss or recoil differs from recombination survivors"
    check_damage(
        model,
        message => edit((kinetic_loss = Q(22),)),
        message => edit((recoil = (Q(0), Q(6), Q(0)),)),
    )
end

@testset "A partial removal retains the parents until a later birth" begin
    for birth in (false, true)
        electrons = [(1 / 8, (0, 1, 0), 1), (5 / 8, (0, 2, 0), 2)]
        ions = [(1 / 8, (0, 3, 0), 2), (5 / 8, (0, 4, 0), 1)]
        species = rows(electrons, ions)
        run = started(
            UNIT,
            species;
            neutral_inventory = birth ? 1 : 0,
            cross_section = CERTAIN,
            E_iz = 1 / 8,
            recombination = deepcopy(ALWAYS),
        )
        step!(run..., 1 / 8)
        @test first.(getfield.(run[1].recombination.events, :ids)) == [1, 2]
        @test run[1].last.events == birth
        # The second electron can cool. The first ion cannot change, and
        # both surviving parents still have their collision positions.
        H._restore_checkpoint_state!(run..., H._checkpoint_state(run...))
        check_damage(
            run,
            "electron survivor" => put(37.0, :source, :inner, :species, 1, :v, 2, 1),
            "ion survivor" => put(37.0, :source, :inner, :species, 2, :v, 2, 1),
            "product origin" => put(3 / 16, :transport, :origins, 1, :ion_position, 1),
            "product origin" => put(11 / 16, :transport, :origins, 2, :electron_position, 1),
        )
    end
end
