using HybridPlasmaPIC, Test
using Serialization: serialize
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)

resident(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
resident(ps::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(resident, ps.x),
    map(resident, ps.v),
    resident(ps.weight),
    resident(ps.id),
    resident(ps.tag),
    ps.q,
    ps.m,
)
snapshot(st) = cuda_electrostatic_host_snapshot(st)
const H = 1 / 16
const HOT = (frequency = (4, 0), temperature = 3 / 8, seed = 818)
function pair(D, T, shape, settings; empty = false)
    rows = [ParticleSet{D,T}(empty ? 0 : 2; q = T(i), m = T(i + 2)) for i in (-1, 1)]
    if !empty
        for (i, ps) in enumerate(rows)
            ps.weight .= (1 / 4, 0)
            for d = 1:D
                ps.x[d] .= ((2i + d) / 4, d / 4)
            end
            for d = 1:3
                ps.v[d] .= ((d - i) / 4, d / 8)
            end
        end
    end
    return cuda_electrostatic_stepper(
        ntuple(_ -> 4, D),
        ntuple(_ -> T(2), D),
        map(resident, rows);
        shape,
        dt = H,
        velocity_bath = settings,
    )
end

function check_coupled(D, T, shape)
    bare = snapshot(step!(init!(pair(D, T, shape, nothing))))
    cold = merge(HOT, (; temperature = 0))
    build(cfg; kwargs...) = pair(D, T, shape, cfg; kwargs...)
    for cfg in (cold, HOT)
        st = init!(build(cfg))
        zero_state = snapshot(st)
        @test zero_state.bath_opening === nothing
        @test zero_state.bath_source.epoch === UInt64(0)
        @test zero_state.schema == 2 && bare.schema == 1
        @test step!(st; dt = 0) === st && isequal(snapshot(st), zero_state)
        s = snapshot(step!(st))
        @test isequal(s.fields, bare.fields)
        a, b = s.species
        old = s.bath_opening[1]
        @test isequal(old, bare.species[1].v)
        @test a.x == bare.species[1].x
        @test isequal(b, bare.species[2])
        @test all(isempty, s.bath_opening[2])
        for d = 1:3
            @test a.v[d][2] == old[d][2]
            if iszero(cfg.temperature)
                @test a.v[d][1] == T(exp(-4H) * old[d][1])
            end
            impulse = (BigFloat(a.v[d][1]) - BigFloat(old[d][1])) / 4
            @test s.bath_source.last_momentum[d] ≈ Float64(impulse) rtol = 4eps(Float64)
        end
        work = sum(d -> BigFloat(a.v[d][1])^2 - BigFloat(old[d][1])^2, 1:3) / 8
        @test s.bath_source.last_work ≈ Float64(work) atol = 1e-15
        @test s.bath_source.total_work === s.bath_source.last_work
        @test cuda_electrostatic_host_diagnostics(st).bath_source == s.bath_source
        mktempdir() do dir
            raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
            save_checkpoint(raw, st)
            archive_run(archive, st; rng_seed = 818)
            expected = snapshot(step!(st))
            for (load!, file) in ((load_checkpoint!, raw), (load_archive!, archive))
                reader = build(cfg; empty = true)
                @test load!(reader, file) === reader
                @test isequal(snapshot(reader), s)
                @test isequal(snapshot(step!(reader)), expected)
            end
            @test_throws ArgumentError load_checkpoint!(build(nothing), raw)
            @test_throws ArgumentError load_checkpoint!(build(merge(cfg, (; seed = 819))), raw)
            for target in (:before, :after, :weightless, :receipt, :alias, :disabled)
                bad = deepcopy(s)
                if target === :receipt
                    receipt = merge(bad.bath_source, (; last_work = 2.0, total_work = 2.0))
                    bad = merge(bad, (; bath_source = receipt))
                elseif target === :alias
                    bad.bath_opening[1] = bad.species[1].v
                elseif target === :disabled
                    bad.bath_opening[2] = deepcopy(bad.bath_opening[1])
                elseif target === :before
                    bad.bath_opening[1][2][1] += T(1 / 16)
                else
                    bad.species[1].v[3][target === :after ? 1 : 2] += T(1 / 8)
                end
                serialize(raw, bad)
                @test_throws ArgumentError load_checkpoint!(st, raw)
                @test isequal(snapshot(st), expected)
            end
            save_checkpoint(raw, st)
            saved = read(raw)
            copyto!(st.motion[1].bath.before[1], T[8, 8])
            @test_throws ArgumentError save_checkpoint(raw, st)
            @test read(raw) == saved
            @test load_checkpoint!(st, raw) === st
            @test isequal(snapshot(st), expected)
        end
        @test snapshot(init!(st)).bath_source.epoch === UInt64(1)
        @test snapshot(st).bath_opening === nothing
    end
end

@testset "Cartesian bath and electric endpoint, $D, $T" for (D, T, shape) in (
    (1, Float32, NGP()),
    (2, Float64, CIC()),
    (3, Float32, TSC()),
    (3, Float64, PCS()),
)
    check_coupled(D, T, shape)
end

@testset "Bath moments, identity and late rejection" begin
    function build(T, k, nu, temp; mass = 2)
        p = ParticleSet{2,T}(k; q = zero(T), m = T(mass))
        fill!(p.weight, T(1 / 4))
        return cuda_electrostatic_stepper(
            (4, 4),
            (T(2), T(2)),
            resident(p);
            dt = H,
            velocity_bath = (frequency = nu, temperature = temp, seed = 93),
        )
    end
    for T in (Float32, Float64)
        n = 16385
        st = init!(build(T, n, 3, 1 / 2))
        for k = 1:4
            s = snapshot(step!(st))
            variance = (1 - exp(-6k * H)) / 4
            for d = 1:3
                v = Float64.(only(s.species).v[d])
                @test abs(sum(v)) < 5sqrt(n * variance)
                @test sum(abs2, v) / n ≈ variance rtol = 5sqrt(2 / n)
                @test s.bath_source.total_momentum[d] ≈ sum(v) / 2 atol = 5e-12
            end
            measured = sum(a -> sum(x -> Float64(x)^2, a), only(s.species).v) / 4
            @test s.bath_source.total_work ≈ measured rtol = 64eps(Float64)
        end
        for k in (0, 257)
            inactive = snapshot(step!(init!(build(T, k, 0, 3))))
            @test all(isempty, only(inactive.bath_opening))
            @test inactive.bath_source.total_work == 0
        end
        empty = snapshot(step!(init!(build(T, 0, 1, 1))))
        @test empty.bath_source.total_work == 0
    end
    # The field solve and both kicks succeed. A finite Float64 sample
    # overflows Float32. No accepted velocity, clock or ledger may change.
    st = init!(build(Float32, 17, 2, 1e90))
    before = snapshot(st)
    @test_throws ArgumentError step!(st)
    @test isequal(snapshot(st), before)
    @test_throws ArgumentError build(Float32, 0, -1, 1)
    @test_throws ArgumentError build(Float64, 4, (1, 2), 1)
end

@testset "Resolved OU noise from a subnormal exposure" begin
    # The exact product is 1.5 minimum Float64 subnormals. Rounding it
    # before taking the square root would raise the variance by one third.
    h = 3 * 0x1p-53
    bath = (frequency = 0x1p-1022, temperature = 0x1p1022, seed = 1023)
    variance = Float64(-expm1(-2 * BigFloat(h) * bath.frequency) * bath.temperature)
    extension = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
    for ratio in (0.75, 1.0, 1.5, 127.5, 256.25), mass in (1.0, 3.0, 1e100)
        duration = ratio * eps()
        c = extension._ces_bath_coefficients(bath.frequency, bath.temperature, mass, duration)
        expected = sqrt(-expm1(-2 * BigFloat(duration) * bath.frequency) * bath.temperature / mass)
        @test c.noise === Float64(expected)
        @test c.attenuation === 1.0
    end
    count = 16384
    for T in (Float32, Float64)
        ps = ParticleSet{1,T}(count; q = zero(T), m = one(T))
        fill!(ps.weight, one(T))
        st = cuda_electrostatic_stepper(
            (5,),
            (T(5),),
            resident(ps);
            dt = h,
            charge_sum = :signed_bins,
            velocity_bath = bath,
        )
        c = only(st.configuration.velocity_bath.coefficients)
        @test c.attenuation === 1.0
        @test c.noise === sqrt(variance)
        s = snapshot(step!(init!(st)))
        observed = sum(v -> sum(abs2, Float64.(v)), only(s.species).v) / (3count)
        @test abs(observed / variance - 1) < 5sqrt(2 / (3count))
    end
end
