using HybridPlasmaPIC, Random, Test

# Both collisional wrappers must construct, initialize and advance through their
# public constructors; a type-header error makes construction impossible.
function collisional_wrapper_species(::Type{T}) where {T}
    g = FourierGrid((8,), (one(T),))
    electrons = ParticleSet{1,T}(4; q = -one(T), m = one(T))
    ions = ParticleSet{1,T}(4; q = one(T), m = T(4))
    for ps in (electrons, ions)
        ps.x[1] .= T[0.1, 0.35, 0.6, 0.85]
        ps.weight .= one(T)
    end
    electrons.v[1] .= T[0.01, -0.02, 0.015, -0.005]
    return g, [electrons, ions]
end

@testset "Collisional wrappers construct and advance" begin
    # Each supported precision is paired with one of the two supported RNG types.
    for (T, rng) in ((Float64, Xoshiro(1)), (Float32, MersenneTwister(1)))
        o = one(T)
        kw = (; dt = T(0.01), rng, coulomb_log = T(10), epsilon0 = o, weight_to_number = o)
        for (Wrapper, build) in (
            (CollisionalEMPICStepper, (g, s) -> EMPIC(g, s; mobile = Bool[true, true])),
            (CollisionalElectrostaticPIC, ElectrostaticPIC),
        )
            g, species = collisional_wrapper_species(T)
            st = Wrapper(build(g, species), species; kw...)
            @test st isa Wrapper
            init!(st, species)
            step!(st, species, T(0.01))
            @test all(ps -> all(isfinite, ps.v[1]), species)
        end
    end
end

@testset "Synchronous electrostatic split accounts for each stage" begin
    H, Q = HybridPlasmaPIC, Rational{BigInt}
    intervals = (1 / 64, 1 / 128, 1 / 64, 3 / 128)
    # Sixteen electrons sit off sixteen ions of equal weight, so the field is nonzero.
    function build(coulomb_log)
        g = FourierGrid((8,), (1.0,))
        electrons = ParticleSet{1,Float64}(16; q = -1.0, m = 1.0)
        ions = ParticleSet{1,Float64}(16; q = 1.0, m = 4.0)
        for (ps, shift, speed) in ((electrons, 1 / 50, 1 / 2), (ions, 0.0, 1 / 8))
            ps.weight .= 1 / 16
            for k = 1:16
                ps.x[1][k] = (k - 1 / 2) / 16 + shift * sinpi(k / 8)
                ps.v[1][k] = speed * cospi(3k / 8)
                ps.v[2][k] = speed * sinpi(3k / 8)
                ps.v[3][k] = speed * cospi(k / 4) / 2
            end
        end
        pair = [electrons, ions]
        wrapper = CollisionalElectrostaticPIC(
            ElectrostaticPIC(g, pair),
            pair;
            dt = 1 / 64,
            rng = Xoshiro(7),
            coulomb_log,
            epsilon0 = 1.0,
            weight_to_number = 1.0,
            split = :coulomb_verlet_coulomb,
            source_accounting = true,
        )
        return wrapper, pair
    end
    phase(species) = deepcopy([(ps.x, ps.v) for ps in species])
    account(st, species) = electrostatic_diagnostics(st, species).source_accounting
    # Exact energy and momentum of the stored state, formed without the wrapper.
    function stored(st, species)
        mass(ps, p) = Q(ps.weight[p]) * Q(ps.m)
        kinetic = sum(mass(ps, p) * Q(v[p])^2 for ps in species for v in ps.v for p = 1:16) / 2
        field = sum(Q(value)^2 for a in st.inner.E for value in a) / 16
        momentum = ntuple(c -> sum(mass(ps, p) * Q(ps.v[c][p]) for ps in species for p = 1:16), 3)
        return (; energy = kinetic + field, momentum)
    end
    function closes(st, species)
        source = account(st, species)
        stages, now = source.cumulative, stored(st, species)
        return source.initial.energy + sum(w -> w.energy, stages) == now.energy && all(
            c -> source.initial.momentum[c] + sum(w -> w.momentum[c], stages) == now.momentum[c],
            1:3,
        )
    end

    # Equal weights: each collision half conserves energy and momentum to roundoff.
    st, species = build(10.0)
    init!(st, species)
    @test any(!iszero, st.inner.E[1]) && closes(st, species)
    for h in intervals
        step!(st, species, h)
        work = account(st, species).last
        for half in (work.opening_collision, work.closing_collision)
            @test abs(half.energy) <= 64 * eps() && maximum(abs, half.momentum) <= 64 * eps()
        end
        @test !iszero(work.verlet.energy) && closes(st, species)
    end

    # Without collisions, the same intervals in reverse order retrace the motion.
    free, markers = build(0.0)
    opening = phase(markers)
    init!(free, markers)
    foreach(h -> step!(free, markers, h), intervals)
    work = account(free, markers).cumulative
    for half in (work.opening_collision, work.closing_collision)
        @test iszero(half.energy) && all(iszero, half.momentum)
    end
    @test closes(free, markers)
    @test all(ps.v != other.v for (ps, other) in zip(species, markers))
    foreach(ps -> foreach(v -> v .*= -1, ps.v), markers)
    init!(free, markers)
    foreach(h -> step!(free, markers, h), reverse(intervals))
    for (ps, (x, v)) in zip(markers, opening)
        @test maximum(abs, rem.(ps.x[1] .- x[1], 1.0, RoundNearest)) <= 64 * eps()
        @test all(c -> maximum(abs, ps.v[c] .+ v[c]) <= 64 * eps(), 1:3)
    end

    # A restart between unequal intervals continues the same random history.
    first_half, particles = build(10.0)
    init!(first_half, particles)
    foreach(h -> step!(first_half, particles, h), intervals[1:2])
    restored, copies = build(10.0)
    mktempdir() do dir
        path = joinpath(dir, "synchronous.chk")
        save_checkpoint(path, first_half, particles)
        load_checkpoint!(restored, copies, path)
    end
    @test phase(copies) == phase(particles)
    @test account(restored, copies) == account(first_half, particles)
    foreach(h -> step!(restored, copies, h), intervals[3:4])
    @test phase(copies) == phase(species) && restored.inner.E == st.inner.E
    @test account(restored, copies) == account(st, species)

    # The latest opening must reproduce the saved endpoint.
    target, untouched = build(10.0)
    before = phase(untouched)
    for alter in (
        opening -> (opening.species[1].v[1][1] += 1 / 8),
        opening -> (opening.electric[1][1] += 1 / 8),
        opening -> rand(opening.rng),
    )
        saved = deepcopy(H._checkpoint_state(st, species))
        alter(saved.source_accounting.last.opening)
        @test_throws ArgumentError H._restore_checkpoint_state!(target, untouched, saved)
        @test phase(untouched) == before
    end
end
