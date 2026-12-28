using HybridPlasmaPIC, Test
using Serialization: serialize
import CUDA

CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)

device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
device(p::ParticleSet{1,T}) where {T} = ParticleSet{1,T}(
    map(device, p.x),
    map(device, p.v),
    device(p.weight),
    device(p.id),
    device(p.tag),
    p.q,
    p.m,
)

# Reduce the exact displacement of the represented velocity, even if a
# velocity conversion during initialization changed its last bit.
function image(x::T, v, h, L) where {T}
    Q = Rational{BigInt}
    z = T(mod(Q(x) + Q(v) * Q(h), Q(L)))
    return z == L ? zero(T) : z
end

function continue_from_files(st, make, snapshot, verify_history)
    mktempdir() do dir
        raw, arc = joinpath(dir, "state"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 17)
        saved = snapshot(st)
        expected = snapshot(step!(st))
        for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            dest = make()
            restore!(dest, path)
            @test isequal(snapshot(dest), saved)
            @test isequal(snapshot(step!(dest)), expected)
        end
        if verify_history
            # The formerly produced endpoint dropped the opening position.
            damaged = deepcopy(saved)
            only(damaged.species).x[1][2] = 0
            serialize(raw, damaged)
            @test_throws ArgumentError load_checkpoint!(st, raw)
            @test isequal(snapshot(st), expected)
        end
    end
end

function electrostatic_turns(T, proper, signed)
    p = ParticleSet{1,T}(6; q = 0)
    p.x[1] .= T[0, 3/8, 3/8, 1/8, 1/4, 1/2]
    p.v[1] .= T[3/4, 3/4, -3/4, -3/4, 3/4, -3/4]
    for (L, h) in ((1, 1 / 8), (1, 2), (1, 4), (1, 2^54), (5 / 8, 2^54))
        make() = cuda_electrostatic_stepper(
            (8,),
            (T(L),),
            device(p);
            dt = T(h),
            shape = TSC(),
            charge_sum = signed ? :signed_bins : nothing,
            relativistic_c = proper ? T(5 / 4) : nothing,
        )
        st = init!(make())
        s = cuda_electrostatic_host_snapshot(step!(st))
        row = only(s.species)
        @test row.v == p.v
        @test row.x[1] == image.(p.x[1], p.v[1], T(h), T(L))
        if proper
            @test only(s.proper)[1] == T(5 / 4) .* p.v[1]
        end
        if L == 1 && h == 2^54
            continue_from_files(st, make, cuda_electrostatic_host_snapshot, proper)
        end
    end
end

@testset "Electrostatic whole and fractional turns" begin
    for (T, signed) in ((Float32, true), (Float64, true), (Float64, false)), proper in (true, false)
        electrostatic_turns(T, proper, signed)
    end
end

@testset "A fractional period in the product residual" for T in (Float32, Float64)
    # (1 + eps)^2 * 2^(2p-3) has fractional part 1/2.
    a = nextfloat(one(T))
    h = ldexp(a, 2precision(T) - 3)
    p = ParticleSet{1,T}(2; q = 0)
    p.x[1] .= T(1 / 8)
    p.v[1] .= (a, -a)
    st = init!(cuda_electrostatic_stepper((8,), (one(T),), device(p); dt = h, shape = NGP()))
    row = only(cuda_electrostatic_host_snapshot(step!(st)).species)
    @test row.x[1] == image.(p.x[1], p.v[1], h, one(T)) == fill(T(5 / 8), 2)
end

# A field-aligned uniform flow has zero force. A lost midpoint or endpoint
# would collapse the uniform population onto one node.
function hybrid_turns(T, sign, cgl, shape)
    n = 8
    p = ParticleSet{1,T}(n)
    p.x[1] .= T.(0:n-1) .+ T(1 / 8)
    p.v[1] .= sign * T(2)^61
    b = (ones(T, n), zeros(T, n), zeros(T, n))
    model = HybridModel(
        cgl ? CGLElectrons(zero(T), zero(T), one(T), one(T)) : IsothermalElectrons(zero(T)),
    )
    make() = cuda_hybrid_stepper(
        (n,),
        (T(n),),
        model,
        device(p);
        dt = T(1 / 16),
        B = map(device, b),
        shape,
    )
    st = init!(make())
    row = only(cuda_hybrid_host_snapshot(step!(st)).species)
    @test row.x == p.x
    @test row.v == p.v
    sign == 1 && cgl && continue_from_files(st, make, cuda_hybrid_host_snapshot, false)
end

@testset "Boris midpoint and endpoint over complete turns" begin
    for T in (Float32, Float64), cgl in (true, false), sign in (-1, 1)
        hybrid_turns(T, sign, cgl, NGP())
    end
    hybrid_turns(Float64, 1, false, TSC())
end

# The distance to the seam is subnormal, though both stored endpoints
# are normal. Check the coordinate after restoring its periodic image.
@testset "Complete turns near the upper edge of a short period" begin
    L = 0x1p-1000
    p = ParticleSet{1,Float64}(2; q = 0)
    p.x[1] .= prevfloat(L)
    p.v[1] .= (0.75, -0.75)
    for proper in (true, false)
        st = init!(
            cuda_electrostatic_stepper(
                (8,),
                (L,),
                device(p);
                dt = 4.0,
                shape = TSC(),
                charge_sum = :signed_bins,
                relativistic_c = proper ? 1.25 : nothing,
            ),
        )
        @test only(cuda_electrostatic_host_snapshot(step!(st)).species).x == p.x
    end
end

# The full step is 2^-24 ± 2^-70. Adding it to prevfloat(1f0)
# rounds to one in Float64 before the periodic image is taken.
@testset "Short Float32 flights on either side of the seam" begin
    x = prevfloat(1.0f0)
    for (v, h) in (
        (ldexp(8_392_705.0f0, -35), ldexp(16_769_026.0f0, -36)),
        (ldexp(nextfloat(1.0f0), -12), ldexp(1.0f0 - eps(1.0f0), -12)),
    )
        Q = Rational{BigInt}
        gap = Q(x) + Q(v) * Q(h) - 1
        @test abs(gap) == 2.0^-70
        endpoint = Float32(max(gap, 0))
        tail = Float64(min(gap, 0))
        for proper in (false, true)
            ps = ParticleSet{1,Float32}(2; q = 0)
            ps.x[1] .= x
            ps.v[1] .= v
            make_es() = cuda_electrostatic_stepper(
                (8,),
                (1.0f0,),
                device(ps);
                dt = h,
                shape = NGP(),
                charge_sum = :signed_bins,
                relativistic_c = proper ? 16.0f0 : nothing,
            )
            es = step!(init!(make_es()))
            a = cuda_electrostatic_host_snapshot(es)
            @test only(a.species).v[1][1] == v
            @test only(a.species).x[1][1] == endpoint
            @test only(a.offsets)[1][1] == tail
            proper && continue_from_files(es, make_es, cuda_electrostatic_host_snapshot, gap > 0)
        end

        p = ParticleSet{1,Float32}(8)
        p.x[1] .= Float32.(0:7) ./ 8
        p.x[1][1] = x
        p.v[1] .= v
        B = map(device, (ones(Float32, 8), zeros(Float32, 8), zeros(Float32, 8)))
        model = HybridModel(CGLElectrons(0.0f0, 0.0f0, 1.0f0, 1.0f0))
        st = cuda_hybrid_stepper((8,), (1.0f0,), model, device(p); dt = h, B, shape = NGP())
        b = cuda_hybrid_host_snapshot(step!(init!(st)))
        @test only(b.species).v[1][1] == v
        @test only(b.species).x[1][1] == endpoint
        @test only(b.gyrotropic.offsets)[1][1] == tail
    end
end
