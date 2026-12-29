# No device access. Check the same policy and record readers used before
# initial allocation and while routing a changed-layout checkpoint.
using HybridPlasmaPIC, Test
import CUDA
const E = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)

function setup(
    T;
    shape = CIC(),
    migration = :neighbor,
    bath = nothing,
    pair = nothing,
    photo = nothing,
    count = 6,
    dt = 0.1,
    background = 0,
    rows = nothing,
)
    seeds = rows === nothing ? [ParticleSet{1,T}(0; q, m) for (q, m) in ((-1, 1), (1, 4))] : rows
    return E._dcp_seed_config(
        (count,),
        (one(T),),
        seeds,
        dt,
        background,
        2,
        migration,
        shape,
        bath,
        pair,
        photo,
    )
end

@testset "Slab configuration and source precision ($T)" for T in (Float32, Float64)
    bath = (frequency = (0.75, 0), temperature = 0.5, seed = 3)
    pair = (weight = 1 // 10, capacity = 64, rate = 7, velocity = (2 // 3, -1, 0))
    photo = (weight = 0.1, capacity = 4, hazard = 0.2, photon_energy = 1.5, binding_energy = 1)
    for shape in (CIC(), TSC()), migration in (:neighbor, :arbitrary)
        base = (T === Float32 ? 21 : 5) + 2 * (shape isa TSC) + (migration == :arbitrary)
        build(; kwargs...) = setup(T; shape, migration, kwargs...)
        cfg = build()
        @test E._dcp_layout_schema(cfg) == base
        @test cfg.dt === T(0.1)
        @test cfg.dx === (one(T) / 6,)
        @test cfg.background_charge === zero(T)
        @test cfg.half_kick === (-cfg.dt / 2, cfg.dt / 8)
        @test E._dcp_layout_schema(build(; bath)) == base + 4
        growth = build(; pair)
        @test E._dcp_layout_schema(growth) == base + 8
        @test growth.pair_supply.weight === T(1 // 10)
        @test growth.pair_supply.velocity === map(T, pair.velocity)
        reaction = build(; photo)
        @test E._dcp_layout_schema(reaction) == base + 12
        @test reaction.photoionization.weight === T(0.1)
        speeds = reaction.photoionization.speeds
        @test speeds isa NTuple{2,T}
        a, b = Rational{BigInt}.(speeds)
        @test (a^2 + 4b^2) / 2 <= 1 // 2
        h = cfg.dt
        time = accumulate(+, fill(h, 10))
        due(t) = floor(Int, 7 * Rational{BigInt}(t))
        source = (
            initial_counts = (0, 0),
            initial_max_id = UInt64(0),
            born = due(last(time)),
            last_born = due(last(time)) - due(time[end-1]),
            last_opening = time[end-1],
        )
        phase =
            (initialized = true, time = last(time), step = 10, last_dt = h, pair_supply = source)
        check(p) = E._dcp_checkpoint_phase(p, (; configuration = growth))
        @test check(phase) === nothing
        @test_throws "latest pair batch" check((;
            phase...,
            pair_supply = (; source..., last_opening = T(0.9)),
        ))
        @test_throws "fixed saved dt" E._dcp_duration(T, nextfloat(h), h)
    end
end

@testset "Float32 grid and source admission" begin
    cfg = setup(Float32)
    # Native division would round onto the next rank. The chart divides
    # the represented values in binary64 before taking the floor.
    @test 0.5f0 / only(cfg.dx) == 3
    @test E._dcp_restart_cell(0.5f0, cfg) == 3
    @test E._dcp_restart_cell(nextfloat(0.5f0), cfg) == 4
    @test_throws "represented cell indices" setup(Float32; count = 2^24 + 1)
    @test_throws "matching the grid" setup(Float32; rows = [ParticleSet{1,Float64}(0)])
    @test_throws ArgumentError setup(Float32; background = 0x1p-160)
    @test_throws ArgumentError setup(Float32; dt = floatmin(Float32))
    pair = (weight = 1, capacity = 5, rate = 1)
    @test_throws ArgumentError setup(Float32; pair = (; pair..., weight = 0x1p-135))
    @test_throws ArgumentError setup(Float32; pair = (; pair..., velocity = (0, 1e45, 0)))
    photo = (weight = 1, capacity = 4, hazard = 1, photon_energy = 1.0, binding_energy = 1)
    @test setup(Float32; photo).photoionization.speeds === (0.0f0, 0.0f0)
    @test_throws ArgumentError setup(Float32; photo = (; photo..., photon_energy = 1e90))
end

@testset "Slab packet words and payload receipts ($T)" for T in (Float32, Float64)
    stride = T === Float32 ? 4 : 7
    @test E._dcp_words(T) == stride
    seed = ParticleSet{1,T}(1)
    @test E._dcp_host_particle_bytes([seed]) == 5sizeof(T) + 12
    @test E._dcp_cell_host_bytes(T) == 2sizeof(T)
    record = (T(-0.0), floatmin(T), -floatmax(T), T(3), T(1 // 5), typemax(UInt64), typemax(UInt32))
    encoded = @inferred E._dcp_record(record...)
    @test length(encoded) == stride
    wire = fill(zero(UInt64), 2stride)
    E._dcp_store_record!(wire, stride, encoded)
    @test all(iszero, wire[1:stride])
    restored = @inferred E._dcp_read_record(wire, stride, T)
    @test restored[1:5] === record[1:5]
    @test restored[6] === record[6]
    @test restored[7] == record[7]
    packet = UInt64[encoded..., 1]
    counts, offsets, payload =
        E._dcp_routed_send((; sent = 1, packets = packet), (; size = 2, rank = 0), T)
    @test counts == [0, stride]
    @test offsets == [0, 0]
    @test payload == collect(encoded)
    for migration in (:neighbor, :arbitrary)
        cfg = setup(T; migration)
        bytes = E._dcp_particle_staging(cfg, (7, 3))
        @test bytes.download == 7 * (sizeof(payload) + 8 * (migration == :arbitrary))
        @test bytes.exchange == 7sizeof(payload)
        @test bytes.upload == 3sizeof(payload)
    end
end
