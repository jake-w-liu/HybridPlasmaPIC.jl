using HybridPlasmaPIC, Test
using Serialization: serialize
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("CUDA Cartesian sources require a GPU")
CUDA.allowscalar(false)
function device(ps::ParticleSet{D,T}) where {D,T}
    f(x) = CUDA.CuArray{eltype(x),1,CUDA.DeviceMemory}(x)
    return ParticleSet{D,T}(
        map(f, ps.x),
        map(f, ps.v),
        f(ps.weight),
        f(ps.id),
        f(ps.tag),
        ps.q,
        ps.m,
    )
end
const H = HybridPlasmaPIC
const Q = H._exact_rational
const SUPPLY =
    (; rate = 25, capacity = 9, weight = 0.3, velocity = (0.125, -0.25, 0.1), seed = 17, tag = 3)
const PHOTO = (;
    capacity = 43,
    weight = 0.3,
    hazard = 5,
    seed = 23,
    photon_energy = 1.25,
    binding_energy = 1,
    tag = 12,
)
snapshot(st) = cuda_electrostatic_host_snapshot(st)
diagnose(st) = cuda_electrostatic_host_diagnostics(st)

function pair(n::NTuple{D}, T; counts = (0, 0), start = UInt64(0)) where {D}
    return map(1:2) do s
        ps = ParticleSet{D,T}(counts[s]; q = T(2s - 3) / 8, m = T(2s - 1))
        for i in eachindex(ps.weight)
            ps.id[i] = start + UInt64(i + (s == 1 ? 0 : counts[1]))
            ps.weight[i] = T(1 / 8)
            for d = 1:D
                ps.x[d][i] = T(1 / 2)
                ps.v[d][i] = T(d) / T(10)
            end
        end
        device(ps)
    end
end

function build(n, T, shape, signed; dt = 0.1, rows = pair(n, T), kwargs...)
    charge_sum = signed ? :signed_bins : nothing
    return init!(cuda_electrostatic_stepper(n, map(T, n), rows; dt, shape, charge_sum, kwargs...))
end

function continuation(st, fresh)
    mktempdir() do dir
        f = joinpath(dir, "raw")
        s = snapshot(st)
        save_checkpoint(f, st)
        archive_run(f * ".a", st; rng_seed = 42)
        step!(st)
        next = snapshot(st)
        for (reader, file) in ((load_checkpoint!, f), (load_archive!, f * ".a"))
            t = fresh()
            reader(t, file)
            @test isequal(snapshot(t), s)
            @test isequal(snapshot(step!(t)), next)
        end
    end
end

function expected_position(slot, seed, L::T, d) where {T}
    k = UInt64(seed)
    code = UInt64(slot)
    words = H._philox4x32_10(
        (code % UInt32, (code >> 32) % UInt32, UInt32(d), 0x50414952),
        (k % UInt32, (k >> 32) % UInt32),
    )
    u = H._counter_unit((UInt64(words[1]) << 32) | UInt64(words[2]), Float64)
    y = T(u * Float64(L))
    return y == L ? zero(T) : y
end

function verify_rows(s, k, policy, slots, drawing_ids)
    a, b = s.species
    p, q = k.initial_counts
    @test k.born == length(a.id) - p == length(b.id) - q
    for i = 1:k.born
        id = k.initial_max_id + 2UInt64(slots[i]) - one(UInt64)
        @test a.id[p+i] == id && b.id[q+i] == id + 1
        @test a.tag[p+i] == b.tag[q+i] == policy.tag
        @test a.weight[p+i] == b.weight[q+i] == policy.weight
        if i > k.born - k.last_born
            draw = drawing_ids ? id : slots[i]
            for d in eachindex(a.x)
                expected = expected_position(draw, policy.seed, s.configuration.L[d], d)
                @test expected == a.x[d][p+i] == b.x[d][q+i]
                if s.offsets !== nothing
                    @test s.offsets[1][d][p+i] == s.offsets[2][d][q+i] == 0.0
                end
            end
        end
    end
end

@testset "Finite supply, native clocks and displacement $n $T" for (n, T, shape, signed) in (
    ((6,), Float32, NGP(), false),
    ((4, 5), Float32, CIC(), true),
    ((4, 3, 2), Float64, PCS(), false),
    ((5,), Float64, TSC(), true),
)
    fresh() = build(n, T, shape, signed; pair_supply = SUPPLY)
    st = build(
        n,
        T,
        shape,
        signed;
        pair_supply = SUPPLY,
        rows = pair(n, T; counts = (1, 1), start = UInt64(1) << 32),
    )
    @test snapshot(st).schema == 8
    @test st.configuration.charge_sum === :signed_bins_v1
    for i = 1:3
        step!(st)
        s = snapshot(st)
        k = s.pair_source
        policy = s.configuration.pair_supply
        @test k.born == min(SUPPLY.capacity, floor(Int, Q(s.time) * SUPPLY.rate))
        @test k.last_opening == Float64(foldl(+, fill(T(0.1), i - 1); init = zero(T)))
        verify_rows(s, k, policy, 1:k.born, true)
        @test s.species[1].x == s.species[2].x
        @test all(iszero, s.fields.rho)
        @test all(a -> all(iszero, a), s.fields.E)
        if T === Float32
            x = Float64(s.species[1].x[1][1]) + s.offsets[1][1][1]
            # Each binary64 position rounds on its own step, before
            # the splitting into the Float32 position and its remainder.
            expected = foldl(+, fill(Float64(T(0.1))^2, i); init = 0.5)
            @test x == expected
            @test s.species[1].x[1][1] === Float32(expected)
            @test s.offsets[1][1][1] === expected - Float64(Float32(expected))
            @test !iszero(s.offsets[1][1][1])
        end
        t = diagnose(st).pair_source.total_transfer
        mass = 4Q(policy.weight) * k.born
        @test t.kinetic_energy == mass * sum(abs2, map(Q, policy.velocity)) / 2
        @test t.momentum == map(v -> mass * Q(v), policy.velocity)
    end
    continuation(st, fresh)
    step!(st)
    @test st.pair_supply.last_born == 0
    @test diagnose(st).pair_source.remaining == 0
    before = snapshot(st)
    @test_throws ArgumentError init!(st)
    @test isequal(snapshot(st), before)
end

@testset "Cold neutral schedule and recoil $n $T" for (n, T, shape, signed) in (
    ((4, 5), Float32, CIC(), true),
    ((4, 3, 2), Float64, PCS(), true),
    ((6,), Float32, NGP(), false),
)
    fresh() = build(n, T, shape, signed; photoionization = PHOTO)
    st = step!(fresh())
    s = snapshot(st)
    @test s.schema == 9
    @test st.configuration.charge_sum === :signed_bins_v1
    phase, records = s.photo_source
    cfg = s.configuration.photoionization
    @test 0 < phase.born < PHOTO.capacity
    @test issorted(records) && sort(last.(records)) == 1:PHOTO.capacity
    @test phase.born == count(x -> Q(first(x)) <= Q(cfg.hazard) * Q(s.time), records)
    verify_rows(s, phase, cfg, last.(records), false)
    @test all(iszero, s.fields.rho)
    a, b = s.species
    t = diagnose(st).photoionization.total_transfer
    @test t.neutral_number_removed == Q(cfg.weight) * phase.born
    @test t.recoil_energy_rounding >= 0
    @test t.photon_energy_absorbed == t.binding_energy + t.kinetic_energy + t.recoil_energy_rounding
    @test t.kinetic_energy == diagnose(st).kinetic_energy
    for d = 1:3
        @test sum(Q, a.v[d]) * Q(cfg.weight) + 3sum(Q, b.v[d]) * Q(cfg.weight) ==
              t.recoil_momentum_rounding[d]
    end
    @test all(i -> count(d -> !iszero(a.v[d][i]), 1:3) == 1, 1:phase.born)
    continuation(st, fresh)
    @test st.pair_supply.born > phase.born
end
include("support/source_history.jl")
source_history((; settings...) -> build((4, 5), Float32, CIC(), true; dt = 1 / 16, settings...))

@testset "Cartesian source limits and atomic restart" begin
    n, T, shape = (4, 5), Float32, CIC()
    make(; kwargs...) = build(n, T, shape, true; kwargs...)
    for law in (
        (; SUPPLY..., weight = 1e-60),
        (; SUPPLY..., velocity = (0, 0, 1e-60)),
        (; SUPPLY..., capacity = typemax(Int)),
        (; SUPPLY..., rate = -1),
    )
        @test_throws ArgumentError make(; pair_supply = law)
    end
    @test_throws ArgumentError make(; pair_supply = SUPPLY, photoionization = PHOTO)
    @test_throws ArgumentError make(; photoionization = PHOTO, relativistic_c = 1)
    @test_throws ArgumentError make(;
        photoionization = PHOTO,
        velocity_bath = (; frequency = 1, temperature = 1, seed = 1),
    )
    @test_throws ArgumentError make(;
        pair_supply = SUPPLY,
        coulomb = (; u_floor = 1, gcoeff = 1, seed = 1),
    )
    @test_throws ArgumentError make(;
        photoionization = (; PHOTO..., photon_energy = 1e-90, binding_energy = 1e-91),
    )
    ids = pair(n, T; counts = (1, 1))
    copyto!(ids[1].id, ids[2].id)
    @test_throws ArgumentError make(; rows = ids, pair_supply = SUPPLY)
    for settings in ((; pair_supply = SUPPLY), (; photoionization = PHOTO))
        st = make(; rows = pair(n, T; counts = (1, 1)), settings...)
        original = snapshot(st)
        opening = st.pair_supply
        for id in (UInt64(0), UInt64(3))
            st.pair_supply = (; opening..., initial_max_id = id)
            @test_throws "source ID origin" step!(st)
            st.pair_supply = opening
            @test isequal(snapshot(st), original)
        end
        @test step!(st).step == 1
    end
    high = typemax(UInt64) - UInt64(2SUPPLY.capacity)
    @test_throws ArgumentError make(;
        rows = pair(n, T; counts = (1, 0), start = high),
        pair_supply = SUPPLY,
    )
    full =
        make(; rows = pair(n, T; counts = (1, 0), start = high - one(UInt64)), pair_supply = SUPPLY)
    for i = 1:4
        step!(full)
    end
    @test last(snapshot(full).species[2].id) == typemax(UInt64)
    @test length(full.species[1].weight) == length(full.species[2].weight) + 1
    limited = step!(make(; pair_supply = (; SUPPLY..., birth_limit = 2)))
    saved = snapshot(limited)
    @test_throws ArgumentError step!(limited)
    @test isequal(snapshot(limited), saved)
    photo = make(; photoionization = PHOTO)
    step!(photo)
    s = snapshot(photo)
    mktempdir() do dir
        path = joinpath(dir, "state")
        for kind in (:velocity, :position, :tag, :offset, :weight, :id, :depth, :clock, :charge)
            bad = deepcopy(s)
            ps = bad.species[2]
            if kind === :velocity
                ps.v[1][1] += 1
            elseif kind === :position
                for row in bad.species
                    row.x[2][end] = nextfloat(row.x[2][end])
                end
            elseif kind === :tag
                ps.tag[end] += 1
            elseif kind === :offset
                bad.offsets[1][1][end] = eps(Float64)
            elseif kind === :weight
                ps.weight[end] = nextfloat(ps.weight[end])
            elseif kind === :id
                ps.id[2] = ps.id[1]
            elseif kind === :depth
                t, slot = bad.photo_source.lifetimes[end]
                bad.photo_source.lifetimes[end] = (nextfloat(t), slot)
            elseif kind === :clock
                phase = (; bad.photo_source.phase..., last_opening = nextfloat(0.0))
                bad = (; bad..., photo_source = (; bad.photo_source..., phase))
            else
                bad.fields.rho[1] = one(T)
            end
            serialize(path, bad)
            @test_throws ArgumentError load_checkpoint!(photo, path)
            @test isequal(snapshot(photo), s)
        end
        for (writer, reader) in (
            (save_checkpoint, load_checkpoint!),
            ((p, st) -> archive_run(p, st; rng_seed = 5), load_archive!),
        )
            writer(path, photo)
            safe = read(path)
            x = photo.species[1].x[1]
            original = copy(x)
            fill!(x, zero(T))
            @test_throws ArgumentError writer(path, photo)
            @test read(path) == safe
            copyto!(x, original)
            reader(photo, path)
            @test isequal(snapshot(photo), s)
        end
    end
    stock = photo.photo_stock
    t, slot = last(s.photo_source.lifetimes)
    copyto!(stock.lifetimes, length(stock.lifetimes), [(nextfloat(t), slot)], 1, 1)
    @test_throws ArgumentError step!(photo)
    copyto!(stock.lifetimes, s.photo_source.lifetimes)
    @test isequal(snapshot(photo), s)
    w = photo.motion[1]
    photo.motion[1] = merge(w, (; x = photo.species[1].x))
    @test_throws ArgumentError step!(photo)
    photo.motion[1] = w
    @test isequal(snapshot(photo), s)
    @test step!(photo).step == 2
end

@testset "Cartesian source inputs round directly to marker precision" begin
    n = (5, 4)
    make(; kwargs...) = build(n, Float32, CIC(), true; dt = 1 / 8, kwargs...)
    above = BigFloat(1) + 0x1p-24 + 0x1p-70
    drift = (above, -above, above)
    law = (; SUPPLY..., capacity = 1, weight = above, velocity = drift)
    light = (; PHOTO..., capacity = 1, weight = above, hazard = 1024)
    s = snapshot(step!(make(; pair_supply = law)))
    @test all(p -> only(p.weight) == nextfloat(1.0f0), s.species)
    @test all(p -> map(only, p.v) == Float32.(drift), s.species)
    p = snapshot(step!(make(; photoionization = light)))
    @test all(r -> only(r.weight) == nextfloat(1.0f0), p.species)

    # The Float64 midpoint would round up to the least normal, but
    # the exact inputs just below it must be refused as subnormals.
    midpoint = BigFloat(0x1p-126) - 0x1p-150
    lower, upper = midpoint - 0x1p-190, midpoint + 0x1p-190
    @test Float32(lower) == prevfloat(floatmin(Float32))
    @test Float32(upper) == floatmin(Float32)
    @test_throws ArgumentError make(; pair_supply = (; law..., weight = lower))
    @test_throws ArgumentError make(; photoionization = (; light..., weight = lower))
    @test_throws ArgumentError make(; pair_supply = (; law..., velocity = (lower, 0, 0)))
    safe = make(; pair_supply = (; law..., weight = upper, velocity = (0, upper, 0)))
    @test safe.configuration.pair_supply.weight == floatmin(Float32)
    @test safe.configuration.pair_supply.velocity[2] == floatmin(Float32)
end

@testset "Rational source values and intervals bracket the rounding midpoint" begin
    n = (5, 4)
    for T in (Float32, Float64)
        a = 1 << (precision(T) + 1)
        lo = (a + 3) // (a + 1)
        hi = (a + 9) // (a + 6)
        @test lo < (big(a) + 2) // big(a) < hi
        drift = (lo, -hi, hi)
        law = (; SUPPLY..., capacity = 1, weight = hi, velocity = drift)
        st = build(n, T, CIC(), true; dt = lo, pair_supply = law)
        @test st.dt === one(T)
        s = snapshot(step!(st; dt = lo))
        u = nextfloat(one(T))
        @test all(p -> only(p.weight) === u, s.species)
        @test all(p -> map(only, p.v) === (one(T), -u, u), s.species)
        for h in (hi, 1 // 0, 1 // (big(1) << 2048))
            @test_throws ArgumentError step!(st; dt = h)
            @test isequal(snapshot(st), s)
        end
    end
end

@testset "Rational clocks and source parameters resolve the first event" begin
    # The two integers both round to 2^54. Their ratio is just above
    # prevfloat(1.0) and must stay below the first pair boundary.
    a = 1 << 54
    r = (a - 1) // (a + 1)
    h = prevfloat(1.0)
    @test Q(h) < r < (Q(h) + 1) / 2
    for T in (Float32, Float64)
        bath = (; frequency = (r, 0), temperature = r, seed = 41)
        st = build(
            (5, 4),
            T,
            CIC(),
            true;
            dt = 1,
            source_order = :bath_then_birth,
            velocity_bath = bath,
            pair_supply = (; SUPPLY..., rate = r),
        )
        @test st.configuration.pair_supply.rate === h
        @test st.configuration.velocity_bath.frequency === (h, 0.0)
        @test st.configuration.velocity_bath.temperature === h
        @test step!(st).pair_supply.born == 0
        @test step!(st).pair_supply.born == 1

        # The one-ulp excess supplies nonzero recoil in both precisions.
        photo = (; PHOTO..., hazard = r, photon_energy = 1, binding_energy = r)
        ion = build((5, 4), T, CIC(), true; dt = 1, photoionization = photo)
        @test ion.configuration.photoionization.hazard === h
        @test ion.configuration.photoionization.binding_energy === h
        transfer = diagnose(step!(ion)).photoionization.last_transfer
        @test transfer.kinetic_energy > 0
        @test transfer.photon_energy_absorbed - transfer.binding_energy ==
              transfer.kinetic_energy + transfer.recoil_energy_rounding
    end
    d1 = build((5,), Float64, CIC(), false; dt = r, pair_supply = (; SUPPLY..., rate = 1))
    @test d1.dt === h
    @test step!(d1; dt = r).pair_supply.born == 0
    @test_throws ArgumentError step!(d1; dt = 1)
    @test d1.step == 1 && d1.time === h
    @test step!(d1; dt = h).pair_supply.born == 1
end
