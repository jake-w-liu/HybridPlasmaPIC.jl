# Capture the actual public launch path, including the status and publication kernels.
using HybridPlasmaPIC, Test, Random
import CUDA
CUDA.functional() || error("Physical NVIDIA device required")
CUDA.allowscalar(false)
include("../../support/cuda_calls.jl")

function inspect(T)
    n = (5, 3, 2)
    g = FourierGrid(n, T.(n))
    gap = eps(T) / 8
    rows = ParticleSet{3,T}(257)
    fill!(rows.x[1], -gap)
    fill!(rows.weight, T(6) / gap^3)
    ps = device(rows)
    f = zeros(T, n)
    f[4, :, :] .= first(rows.weight)
    field = device(f)
    grid = similar(field)
    force = ntuple(_ -> similar(ps.weight), 3)
    b = ntuple(_ -> device(zeros(T, 257)), 3)
    deposit() = deposit_scalar!(grid, ps, ps.weight, g, PCS())
    gather() = gather_vector!(force, (field, field, field), ps, g, PCS())
    push() = push_gathered!(ps, force, b, T(1 / 32))
    wrap() = apply_periodic!(ps, T.((0, 0, 0)), g.L)
    for (name, op) in pairs((; deposit, gather, push, wrap))
        stream, context = CUDA.stream(), CUDA.context()
        buf = IOBuffer()
        CUDA.@device_code_ptx io = buf op()
        ptx = String(take!(buf))
        @test occursin(".entry", ptx)
        op()
        timed = CUDA.@timed op()
        trace = transfers(op)
        @test trace.calls == 1 && trace.downloaded == 24 && iszero(trace.uploaded)
        @test CUDA.stream() === stream && CUDA.context() == context
        println((;
            T,
            name,
            entries = count(".entry", ptx),
            f32 = count(".f32", ptx),
            f64 = count(".f64", ptx),
            ftz = count(".ftz", ptx),
            instructions = unique(m.match for m in eachmatch(r"[a-z0-9.]+\.ftz\.[a-z0-9.]+", ptx)),
            round = count(".rn", ptx),
            timed.time,
            timed.cpu_bytes,
            timed.gpu_bytes,
            trace...,
        ))
        if name === :gather
            @test all(v -> maximum(abs, Array(v) .- 1) <= 8eps(T), force)
            @test sum(Array(grid)[4, :, :]) ≈ T(257) rtol = 8eps(T)
        end
    end
end

println((; julia = VERSION, cuda = Base.pkgversion(CUDA), gpu = CUDA.name(CUDA.device())))
@testset "PTX and copies for the public D3 path" begin
    for T in (Float32, Float64)
        inspect(T)
    end
end

@testset "Pressure conversion on CUDA $T" for T in (Float32, Float64)
    unit(k) = PlasmaUnits{T}(1, ldexp(one(T), k), 1, 1, 1, 1)
    k = T === Float32 ? 75 : 515
    a = T[0, -0.0, nextfloat(zero(T)), -floatmin(T), 1, -1, floatmax(T), Inf, -Inf, NaN]
    z = complex.(a, reverse(a))
    for n in ((10,), (2, 5), (5, 2, 1)), shift in (1, -1, k, -k)
        # For the wide cases the pressure scale alone overflows or
        # underflows. The mathematical result can still be finite.
        input = device(reshape(copy(z), n))
        for (convert, power) in ((to_SI, 2shift), (to_normalized, -2shift))
            expected = complex.(ldexp.(real.(z), power), ldexp.(imag.(z), power))
            result = convert(input, :pressure, unit(shift))
            @test result isa typeof(input)
            @test size(result) == n
            @test isequal(vec(Array(result)), expected)
            @test isequal(vec(Array(input)), z)
        end
    end
    ordinary = device(ones(T, 257))
    convert_pressure() = to_SI(ordinary, :pressure, unit(1))
    @test all(==(T(4)), Array(convert_pressure()))
    traffic = transfers(convert_pressure)
    println((; T, operation = :normalize, traffic...))
    @test iszero(traffic.uploaded) && 0 < traffic.downloaded <= 24
end

@testset "Device periodic images across exponents $T" for T in (Float32, Float64)
    rng = Xoshiro(95)
    U = T === Float32 ? UInt32 : UInt64
    tiny = floatmin(T)
    a = filter(isfinite, reinterpret(T, rand(rng, U, 2048)))
    append!(a, tiny .* rand(rng, T, 256))
    append!(a, .-a)
    Q = Rational{BigInt}
    host = ParticleSet{1,T}(length(a))
    copyto!(host.x[1], a)
    mismatches = 0
    for (lo, hi) in (
        (zero(T), nextfloat(tiny)),
        (-3tiny, 5tiny),
        (3tiny, 7tiny),
        (-7tiny, -3tiny),
        (zero(T), T(1 / 3)),
        (zero(T), prevfloat(one(T))),
        (zero(T), floatmax(T)),
    )
        row = device(host)
        apply_periodic!(row, (lo,), (hi,))
        expected = map(a) do x
            y = T(Q(lo) + mod(Q(x) - Q(lo), Q(hi) - Q(lo)))
            return y == hi ? lo : y
        end
        actual = Array(only(row.x))
        mismatches += count(actual .!= expected)
        @test actual == expected
    end
    println((; T, seed = 95, images = 7length(a), mismatches))
end
