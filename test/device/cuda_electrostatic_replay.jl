using HybridPlasmaPIC, Test
using Serialization: serialize
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)

resident(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
resident(ps::ParticleSet{1,T}) where {T} = ParticleSet{1,T}(
    map(resident, ps.x),
    map(resident, ps.v),
    resident(ps.weight),
    resident(ps.id),
    resident(ps.tag),
    ps.q,
    ps.m,
)
snapshot(st) = cuda_electrostatic_host_snapshot(st)

@testset "CIC coordinate lost before weighting, $T $charge_sum $pair_supply" for (
    T,
    charge_sum,
    pair_supply,
) in (
    (Float32, nothing, nothing),
    (Float32, :signed_bins, nothing),
    (Float64, nothing, nothing),
    (Float64, :signed_bins, nothing),
    (Float64, nothing, (rate = 1, capacity = 1, weight = 1 / 8)),
)
    x, dx, weight =
        T === Float32 ? (2.0f0^-120, 2.0f0^40, 2.0f0^100) : (0x1p-1000, 0x1p100, 0x1p970)
    Q = Rational{BigInt}
    @test iszero(x / dx)
    @test floatmin(T) < Q(weight) * Q(x) / Q(dx)^2 < one(T)
    function build(z, v = zero(T))
        rows = [ParticleSet{1,T}(1; q = T(q), m = one(T)) for q in (-1, 1)]
        for (i, ps) in enumerate(rows)
            ps.id[1], ps.weight[1] = i, weight
        end
        rows[2].x[1][1], rows[2].v[1][1] = z, v
        cuda_electrostatic_stepper(
            (8,),
            (8dx,),
            map(resident, rows);
            dt = T(1 / 8),
            shape = CIC(),
            charge_sum,
            pair_supply,
        )
    end
    trial = build(x)
    @test_throws ArgumentError init!(trial)
    @test !trial.initialized
    st = init!(build(zero(T), 8x))
    before = snapshot(st)
    @test all(iszero, before.fields.rho)
    @test_throws ArgumentError step!(st)
    @test isequal(snapshot(st), before)
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 0)
        original = read(raw), read(arc)
        fill!(st.species[2].x[1], x)
        @test_throws ArgumentError save_checkpoint(raw, st)
        @test_throws ArgumentError archive_run(arc, st; rng_seed = 0)
        @test (read(raw), read(arc)) == original
        fill!(st.species[2].x[1], zero(T))
        bad = deepcopy(before)
        bad.species[2].x[1][1] = x
        serialize(raw, bad)
        save_run(arc, bad, load_run(arc).meta)
        for (load!, file) in ((load_checkpoint!, raw), (load_archive!, arc))
            @test_throws ArgumentError load!(st, file)
            @test isequal(snapshot(st), before)
        end
    end
    legal = init!(build(dx * floatmin(T)))
    @test snapshot(legal).fields.rho[2] == weight * floatmin(T) / dx
end

function replay_range(T, shape, count, rule)
    # A node-centred marker deposits onto one node. The final charge is
    # unchanged after rounding even when intermediate arithmetic is invalid.
    q, dx, background = if rule === :density
        (8, 4, 1)
    elseif rule === :product
        (1 / 8, 1, 1)
    elseif rule === :negative
        (-1 / 8, 1, 1)
    else
        (1.5, 1, -floatmin(T))
    end
    pop = ParticleSet{1,T}(count; q = T(q), m = one(T))
    fill!(pop.weight, zero(T))
    rows = [pop]
    if rule === :sum
        # A second species would hide the subnormal partial sum.
        second = ParticleSet{1,T}(1; q = one(T), m = one(T))
        second.weight[1] = one(T)
        push!(rows, second)
    end
    build() = cuda_electrostatic_stepper(
        (4,),
        (T(4dx),),
        map(resident, rows);
        dt = T(1 / 4),
        background_charge = T(background),
        shape,
    )
    st = init!(build())
    before = snapshot(st)
    pop.weight[1] = floatmin(T)
    @test_throws ArgumentError init!(build())
    mktempdir() do dir
        raw, archive, bad = joinpath.(dir, ("raw", "archive", "bad"))
        save_checkpoint(raw, st)
        archive_run(archive, st; rng_seed = 71)
        original = read(raw), read(archive)
        altered = deepcopy(before)
        altered.species[1].weight[1] = pop.weight[1]
        serialize(bad, altered)
        @test_throws ArgumentError load_checkpoint!(st, bad)
        @test isequal(snapshot(st), before)

        copyto!(st.species[1].weight, pop.weight)
        @test_throws ArgumentError save_checkpoint(raw, st)
        @test_throws ArgumentError archive_run(archive, st; rng_seed = 71)
        @test (read(raw), read(archive)) == original

        # At the normal boundary the envelope for k > 2 straddles
        # inadmissible values. A feasible ordering must still round-trip.
        pop.weight[1] = (rule === :density ? 4 : rule === :sum ? 2 : 8) * floatmin(T)
        legal = init!(build())
        save_checkpoint(raw, legal)
        @test isequal(snapshot(load_checkpoint!(st, raw)), snapshot(legal))
        archive_run(archive, legal; rng_seed = 71)
        @test isequal(snapshot(load_archive!(st, archive)), snapshot(legal))
    end
end

@testset "CUDA charge replay arithmetic, $T, $shape" for (T, shape) in (
    (Float32, NGP()),
    (Float64, NGP()),
    (Float64, CIC()),
)
    for count in (1, 5), rule in (:product, :negative, :density, :sum)
        @testset "$rule, $count markers" begin
            replay_range(T, shape, count, rule)
        end
    end
end

@testset "Lost electric sample $charge_sum" for charge_sum in (nothing, :signed_bins)
    # The coincident pair cancels identically. A spike Q at node one
    # gives E = (0,Q/π,0,-Q/π) after projecting DC and Nyquist. At x
    # the CIC product x*E[2] vanishes, yet q/m = 1/Q gives a normal
    # opening half kick of x/(2π). Check both halves of the interval.
    Q = 0x1p-550
    x = 0x1p-540
    function build(late)
        rows = [ParticleSet{1,Float64}(1; q, m = Q) for q in (1.0, -1.0)]
        for p in rows
            p.weight[1] = 0x1p-250
            p.x[1][1], p.v[1][1] = late ? (0.0, x) : (x, 0.0)
        end
        source = ParticleSet{1,Float64}(1)
        source.weight[1] = Q
        push!(rows, source)
        for (i, p) in enumerate(rows)
            p.id[1] = i
        end
        init!(cuda_electrostatic_stepper((4,), (4.0,), map(resident, rows); dt = 1.0, charge_sum))
    end
    for late in (false, true)
        st = build(late)
        before = snapshot(st)
        e = charge_sum === nothing ? before.fields.Ex : before.fields.E[1]
        @test e[2] ≈ Q / π rtol = 4eps()
        @test iszero(e[1]) && iszero(x * e[2])
        @test isfinite(x / (2π)) && x / (2π) >= floatmin(Float64)
        @test_throws ArgumentError step!(st)
        @test isequal(snapshot(st), before)
    end
end

@testset "A positive cubic tail in resident charge $T $charge_sum" for T in (Float32, Float64),
    charge_sum in (nothing, :signed_bins)

    x, weight = T === Float32 ? (2.0f0^-50, 2.0f0^100) : (0x1p-360, 0x1p970)
    target = T(Rational{BigInt}(x)^3 * Rational{BigInt}(weight) / 6)
    @test iszero(x^3 / 6) && target > floatmin(T)
    function build(z, v)
        rows = [ParticleSet{1,T}(1; q = T(q), m = one(T)) for q in (-1, 1)]
        for (i, ps) in enumerate(rows)
            ps.id[1], ps.weight[1] = i, weight
        end
        rows[2].x[1][1], rows[2].v[1][1] = z, v
        cuda_electrostatic_stepper(
            (8,),
            (T(8),),
            map(resident, rows);
            dt = T(1 / 8),
            shape = PCS(),
            charge_sum,
        )
    end
    st = init!(build(zero(T), 8x))
    initial = snapshot(st)
    @test all(iszero, initial.fields.rho)
    if T === Float32
        @test snapshot(init!(build(x, zero(T)))).fields.rho[3] == target
        @test snapshot(step!(st)).fields.rho[3] == target
    else
        @test_throws ArgumentError init!(build(x, zero(T)))
        @test_throws ArgumentError step!(st)
        @test isequal(snapshot(st), initial)
    end
    before = snapshot(st)
    mktempdir() do dir
        file = joinpath(dir, "cubic")
        save_checkpoint(file, st)
        load_checkpoint!(st, file)
        @test isequal(snapshot(st), before)
        stale = deepcopy(initial)
        stale.species[2].x[1][1] = x
        serialize(file, stale)
        @test_throws ArgumentError load_checkpoint!(st, file)
        @test isequal(snapshot(st), before)
    end
end
