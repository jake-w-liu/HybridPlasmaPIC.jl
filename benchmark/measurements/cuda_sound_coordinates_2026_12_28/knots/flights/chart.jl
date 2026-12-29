include("header.jl")
using Random
const Q = Rational{BigInt}
function sample_chart!(status, out, shape, x, dx, n)
    p = (Int(CUDA.blockIdx().x) - 1) * Int(CUDA.blockDim().x) + Int(CUDA.threadIdx().x)
    if p <= length(out)
        b, w = only(cu._cx_stencil(status, shape, (x,), p, (dx,), (n,)))
        @inbounds out[p] = (b, w)
    end
    return nothing
end
function basis(shape, z)
    r = abs(z)
    if shape isa NGP
        return -1 // 2 <= z < 1 // 2 ? one(z) : zero(z)
    elseif shape isa CIC
        return max(1 - r, zero(z))
    elseif shape isa TSC
        return r <= 1 // 2 ? 3 // 4 - r * r : max(3 // 2 - r, zero(z))^2 / 2
    else
        return r <= 1 ? 2 // 3 - r * r + r^3 / 2 : max(2 - r, zero(z))^3 / 6
    end
end
function candidates(n, L)
    dx = Float32(L / n)
    rng = MersenneTwister(211 + n)
    pairs = Tuple{Float32,Float64}[]
    function push_if_valid(z, low)
        0 <= z < L || return
        origin = iszero(z) && low < 0 ? L : z
        gap = abs(Float64(origin) - (low < 0 ? prevfloat(origin) : nextfloat(origin)))
        2abs(low) < gap || (2abs(low) == gap && iseven(reinterpret(UInt32, origin))) || return
        push!(pairs, (z, low))
    end
    for a in unique([0, 1, 2, 3, n ÷ 2, n ÷ 2 + 1, n - 3, n - 2, n - 1, n]),
        f in (0, 1 // 2, 1 // 8, 7 // 8)

        j = a + f
        0 <= j <= n || continue
        target = Q(j) * Q(dx)
        x = Float32(target)
        z = x == L ? 0.0f0 : x
        offset = Float64(target - Q(x))
        push_if_valid(z, offset)
        for δ in (prevfloat(offset), nextfloat(offset))
            abs(δ) >= floatmin(Float64) && push_if_valid(z, δ)
        end
        for e in (-20, -25, -36, -51, -54, -61, -70, -101, -150), sign in (-1, 1)
            shift = sign * ldexp(Float64(dx), e)
            push_if_valid(z, offset + shift)
            push_if_valid(z, shift)
        end
    end
    for i = 1:316
        x = Float32(rand(rng) * L)
        x < L || continue
        push_if_valid(x, 0.0)
        push_if_valid(x, (rand(rng) - 0.5) * eps(x))
    end
    unique!(pairs)
    return pairs
end
function check_chart(n, L, pairs, shape)
    dx = L / n
    x = (; coordinate = device(first.(pairs)), residual = device(last.(pairs)), width = L)
    m = shape isa NGP ? 1 : shape isa CIC ? 2 : shape isa TSC ? 3 : 4
    out = device(fill((0, ntuple(_ -> 0.0, m)), length(pairs)))
    status = device(zeros(Int64, 3))
    CUDA.@cuda threads = 128 blocks = cld(length(pairs), 128) sample_chart!(
        status,
        out,
        shape,
        x,
        dx,
        n,
    )
    CUDA.synchronize()
    @test iszero(Array(status))
    mr, mp = 0.0, 0.0
    worst = nothing
    challenges = [0, 0, 0]
    for ((x0, t), (b, w)) in zip(pairs, Array(out))
        seam = iszero(x0) && t < 0
        s = (Q(seam ? L : x0) + Q(t)) / Q(dx)
        k = floor(Int, s)
        @assert k - 2 <= b <= k + 2
        mp = max(mp, abs(sum(w) - 1))
        for j = k-3:k+3
            e = Float64(basis(shape, s - j))
            v = b <= j < b + m ? w[j-b+1] : 0.0
            δ = e == 0 ? (v == 0 ? 0.0 : Inf) : abs(v - e) / e
            if δ > mr
                worst = (x0, t, j, b, w, e, v)
                mr = δ
            end
        end
        if shape isa NGP
            correct = round(Int, s, RoundNearestTiesUp)
            challenges[1] += correct != round(Int, s, RoundNearest)
            challenges[2] += correct != round(Int, Q(seam ? L : x0) / Q(dx), RoundNearestTiesUp)
            challenges[3] += seam && correct != round(Int, n + Q(t) / Q(dx), RoundNearestTiesUp)
        elseif seam
            challenges[3] += basis(shape, s - k) != basis(shape, n + Q(t) / Q(dx) - k)
        end
    end
    println((n, L, shape, length(pairs), mr, mp, challenges, mr > 16eps(Float64) ? worst : nothing))
    @test mp <= 4eps(Float64)
    @test mr <= 16eps(Float64)
    return challenges
end
@testset "Rational spline traces" begin
    challenges = [0, 0, 0]
    for (n, L) in (
        (2, 1.0f0),
        (3, 1.0f0),
        (7, 7.0f0),
        (19, 1.625f0),
        (32, 16.0f0),
        (127, 1.9f0),
        (131, 2.0f0^-100),
        (257, 2.0f0^122),
        (2049, 0.75f0),
        (1 << 23, 1.0f0),
        ((1 << 24) - 3, 3.14f0),
        (1 << 24, 2.0f0^24),
    )
        pairs = candidates(n, L)
        for shape in (NGP(), CIC(), TSC(), PCS())
            challenges .+= check_chart(n, L, pairs, shape)
        end
        flush(stdout)
    end
    println("challenge counts ", challenges)
    @test all(>(0), challenges)
end
