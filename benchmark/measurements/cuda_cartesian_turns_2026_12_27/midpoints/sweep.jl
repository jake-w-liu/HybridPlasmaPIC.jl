using HybridPlasmaPIC, Test, Random, LinearAlgebra
import CUDA

CUDA.functional() || error("A physical NVIDIA GPU is required")
CUDA.allowscalar(false)
const H = HybridPlasmaPIC
const K = Base.get_extension(H, :HybridPlasmaPICCUDAExt)
const Q = Rational{BigInt}
@assert VERSION >= v"1.13" && !haskey(ENV, "PMI_RANK")
@show VERSION pathof(H) pkgversion(CUDA) CUDA.name(CUDA.device())

function drift!(out, position, velocity, step, period)
    i = K._ch_index()
    if i <= length(position)
        @inbounds begin
            x = position[i]
            δ = 0.0
            for k = 1:4
                x, δ = K._cx_compensated_drift(x, δ, velocity[i, k], step[i, k], period[i])
                out[i, k] = (x, δ, K._cx_offset_valid(x, δ, period[i], true))
            end
        end
    end
    return nothing
end

function check(n)
    rng = Xoshiro(72)
    r() = ldexp(0.5f0 + rand(rng, Float32) / 2, rand(rng, -125:126))
    lengths = [i % 4 == 1 ? 8.0f0 : r() for i = 1:n]
    position = [
        i % 3 == 0 ? 0.0f0 : min(prevfloat(L), Float32(rand(rng) * L)) for
        (i, L) in enumerate(lengths)
    ]
    speed = [rand(rng, (-1, 1)) * r() for i = 1:n, k = 1:4]
    step = [r() for i = 1:n, k = 1:4]
    # Cancellation from opposite kicks, with and without a seam crossing.
    for i = 4:4:n
        speed[i, 2] = -speed[i, 1]
        step[i, 2] = step[i, 1]
    end
    device = map(CUDA.CuArray, (position, speed, step, lengths))
    out = CUDA.CuArray{Tuple{Float32,Float64,Bool}}(undef, n, 4)
    CUDA.@cuda fastmath = false threads = 128 blocks = cld(n, 128) drift!(out, device...)
    results = Array(out)
    invalid = errors = long = seam = 0
    for i = 1:n
        x, L, δ = position[i], lengths[i], 0.0
        for k = 1:4
            v, h = speed[i, k], step[i, k]
            z, low, ok = results[i, k]
            origin = iszero(z) && low < 0 ? L : z
            if !(ok && 0 <= z < L && H._from_exact(Float32, Q(origin) + Q(low)) == origin)
                invalid += 1
                invalid <= 4 && @show i k x δ v h L z low ok
            end
            precise = mod(Q(x) + Q(δ) + Q(v) * Q(h), Q(L))
            ref = H._from_exact(Float32, precise)
            target = ref == L ? 0.0f0 : ref
            if z != target
                errors += 1
                errors <= 6 && @show i k x δ v h L z low target
            end
            long += abs(Float64(v) * h) >= L
            seam += iszero(z) && low < 0
            x, δ = z, low
        end
    end
    @show n long seam invalid errors
    @test long > n
    @test seam > 0
    @test iszero(invalid)
    @test iszero(errors)
end
@testset "GPU periodic drift from the accepted high and low words" check(100000)
