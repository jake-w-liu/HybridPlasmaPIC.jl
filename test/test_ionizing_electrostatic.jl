module TestIonizingElectrostatic
using HybridPlasmaPIC, Random, Serialization, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

function fixture(::Type{T}; neutral = 8, section = 4096, seed = 702) where {T}
    g = FourierGrid((8,), (one(T),))
    e = ParticleSet{1,T}(2; q = -1, m = 1)
    i = ParticleSet{1,T}(2; q = 1, m = 4)
    e.x[1] .= i.x[1] .= T[1/8, 5/8]
    e.v[1] .= one(T)
    e.weight .= i.weight .= one(T)
    e.id .= UInt64[1, 2]
    i.id .= UInt64[3, 4]
    species = [e, i]
    st = IonizingElectrostaticPIC(
        g,
        species;
        neutral_inventory = neutral,
        cross_section = section,
        E_iz = T(1 / 8),
        rng = Xoshiro(seed),
    )
    return st, species
end

function state(st, species)
    packet = H._checkpoint_state(st, species)
    return merge(deepcopy(packet), (rng = rand(copy(packet.rng), UInt64, 8),))
end

@testset "Actual growth, reservoir debit and charged newcomer phase" begin
    for T in (Float32, Float64)
        st, species = fixture(T; neutral = 2)
        e, i = species
        addresses = (e.x[1], i.x[1])
        init!(st, species)
        h = T(1 / 64)
        @test step!(st, species, h) === st
        @test e.x[1] === addresses[1] && i.x[1] === addresses[2]
        @test e.id == UInt64[1, 2, 5, 7] && i.id == UInt64[3, 4, 6, 8]
        @test e.x[1][3:4] == i.x[1][3:4] == T[1/8+h, 5/8+h]
        @test e.weight[3:4] == i.weight[3:4] == ones(T, 2)
        @test any(!iszero, st.inner.E[1])
        # Their physical birth velocity is zero. Stored v is the preceding
        # half level from the actual post-birth Poisson field at each new row.
        for ps in species
            sampled = ntuple(_ -> zeros(T, 4), 3)
            gather_vector!(sampled, st.inner.E, ps, st.inner.g, CIC())
            @test any(!iszero, sampled[1][3:4])
            back = [-T(Q(h) * Q(ps.q) * Q(sampled[1][p]) / (2 * Q(ps.m))) for p = 3:4]
            @test isapprox(ps.v[1][3:4], back; rtol = 8eps(T), atol = zero(T))
        end
        d = electrostatic_diagnostics(st, species)
        r = d.last_ionization
        @test iszero(d.net_charge) && iszero(d.neutral_remaining)
        @test d.nextid == UInt64(9) && r.events == 2 && r.neutral == 2 && r.binding == 1 // 4
        @test r.kinetic_loss == 1 - sum(v -> Q(v)^2 / 2, e.v[1][1:2])
        @test abs(r.kinetic_loss - r.binding) <= 8Q(eps(T))
        @test r.recoil == (2 - sum(Q, e.v[1][1:2]), 0, 0)
        @test r.birth_phase_energy > 0
        advanced_stream = rand(copy(st.rng), UInt64, 8)
        step!(st, species, h / 2)
        @test rand(copy(st.rng), UInt64, 8) == advanced_stream
        @test electrostatic_diagnostics(st, species).last_ionization.events == 0
    end

    st, species = fixture(Float64; neutral = 2)
    e, i = species
    e.v[1] .= [1.0, 0.25]
    e.weight .= i.weight .= [1.5, 0.5]
    init!(st, species)
    step!(st, species, 1 / 64)
    receipt = electrostatic_diagnostics(st, species).last_ionization
    cooled = Q(e.v[1][1])
    @test receipt.events == 1 && receipt.neutral == 3 // 2 && e.v[1][2] == 0.25
    @test receipt.kinetic_loss == (3 // 4) * (1 - cooled^2)
    @test receipt.recoil == ((3 // 2) * (1 - cooled), 0, 0)
end

@testset "Late depletion rolls back both populations, fields, ids, clock and RNG" begin
    st, species = fixture(Float64; neutral = 1)
    init!(st, species)
    original = state(st, species)
    @test_throws ArgumentError step!(st, species, 1 / 64)
    @test all(ps -> nparticles(ps) == 4, st.inner.collection.staged)
    @test rand(copy(st.candidate_rng), UInt64, 8) != original.rng
    @test isequal(state(st, species), original)
end

@testset "Seed ID uniqueness in ordered and unordered lists" begin
    first_id(a, b) = H._ionizing_es_first_id(UInt64.(a), UInt64.(b))
    @test first_id([], []) == 1
    @test first_id([1, 2], [3, 4]) == first_id([1, 4], [2, 3]) == first_id([4, 1], [3, 2]) == 5
    rejected = (
        ([1, 2], [2, 3]),
        ([1, 1], [2]),
        ([2, 1], [3, 1]),
        ([0, 1], [2]),
        ([1], [typemax(UInt64)]),
    )
    for (a, b) in rejected
        @test_throws ArgumentError first_id(a, b)
    end
end

@testset "No rate conversion for empty populations" begin
    g = FourierGrid((8,), (1.0,))
    species = [ParticleSet{1,Float64}(0; q = q) for q in (-1, 1)]
    st = IonizingElectrostaticPIC(
        g,
        species;
        neutral_inventory = 2.0,
        cross_section = floatmax(Float64),
        E_iz = 0.0,
        rng = Xoshiro(702),
    )
    init!(st, species)
    stream = rand(copy(st.rng), UInt64, 8)
    step!(st, species, 1 / 64)
    d = electrostatic_diagnostics(st, species)
    @test d.step == 1 && d.neutral_remaining == 2 && iszero(d.total_ionization.events)
    @test rand(copy(st.rng), UInt64, 8) == stream
end

@testset "Ionization raw and archive growth continuation" begin
    source, incoming = fixture(Float64)
    init!(source, incoming)
    step!(source, incoming, 1 / 64)
    entry = state(source, incoming)
    @test !isequal(entry.rng, rand(Xoshiro(702), UInt64, 8))
    @test step!(source, incoming, 0.0) === source
    @test isequal(state(source, incoming), entry)
    mktempdir() do dir
        raw, archive = joinpath(dir, "birth.chk"), joinpath(dir, "birth.run")
        save_checkpoint(raw, source, incoming)
        archive_run(archive, source, incoming; rng_seed = 702)
        target, outgoing = fixture(Float64; seed = 705)
        x = outgoing[2].x[1]
        @test load_checkpoint!(target, outgoing, raw) === target
        @test x === outgoing[2].x[1] && isequal(state(target, outgoing), entry)
        step!(source, incoming, 1 / 128)
        step!(target, outgoing, 1 / 128)
        @test isequal(state(target, outgoing), state(source, incoming))
        @test load_archive!(target, outgoing, archive) === target
        @test isequal(state(target, outgoing), entry)
        payload = deserialize(raw)
        edited = merge(payload, (nextid = payload.nextid + one(UInt64),))
        open(io -> serialize(io, edited), raw, "w")
        @test_throws ArgumentError load_checkpoint!(target, outgoing, raw)
        @test isequal(state(target, outgoing), entry)

        # Changing a newborn's transverse velocity and both matching phase
        # receipts passed the budget-only validation. Replay the saved half
        # kick so the field and velocity must also agree row by row.
        ion = payload.inner.species[2]
        old = Q(ion.v[2][end])
        ion.v[2][end] = 1.0
        mass = Q(ion.m) * Q(ion.weight[end])
        change = (
            birth_phase_energy = payload.last.birth_phase_energy + mass * (1 - old^2) / 2,
            birth_phase_momentum = payload.last.birth_phase_momentum .+ (0, mass * (1 - old), 0),
        )
        edited = merge(
            payload,
            (last = merge(payload.last, change), total = merge(payload.total, change)),
        )
        open(io -> serialize(io, edited), raw, "w")
        @test_throws ArgumentError(
            "ionizing ES newborn velocity differs from the carried half step",
        ) (load_checkpoint!(target, outgoing, raw))
        @test isequal(state(target, outgoing), entry)
    end
end
end # module
