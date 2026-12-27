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
