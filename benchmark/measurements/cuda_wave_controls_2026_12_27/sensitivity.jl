# Two deliberately separate experiments. Preserve the same order screens,
# including the failures, when changing either the coordinate precision or
# the directional stencil. Neither policy is a change to a production path.
using LinearAlgebra, Test

# Full dense TSC deposition and gather, and the derivative matrix of the
# even periodic trigonometric interpolant. T selects the initial precision
# only. All force and integration operations below use Float64.
function density_response(m, g, T, policy)
    nodes = 0:m-1
    D = [
        i == j ? 0.0 : pi * (-1.0)^(i - j) * cospi((i - j) / m) / sinpi((i - j) / m) for
        i in nodes, j in nodes
    ]
    cosine = cospi.(2 .* nodes ./ m)
    A = 1 / 128
    x = [(j + 0.5) / (4m) for j = 0:4m-1]
    v = Float64.(T.(A .* sinpi.(2x)))
    gamma = Float64(T(g))
    p0 = Float64(inv(T(g)))
    tail = zeros(4m)
    W = zeros(m, 4m)
    n = zeros(m)
    p = zeros(m)
    E = zeros(m)
    a = zeros(4m)
    h = 1 / (32m)
    for it = 1:8m
        # The initial density is uniform and has zero force.
        v .+= h .* a
        for j in eachindex(x)
            z = x[j] + (v[j] * h + tail[j])
            quantize = policy in (:drift, :carry) || (policy == :last && it == 8m)
            x[j] = quantize ? Float64(Float32(z)) : z
            tail[j] = policy == :carry ? z - x[j] : 0.0
            for k in nodes
                r = abs(rem(m * x[j] - k, m, RoundNearest))
                W[k+1, j] = r < 0.5 ? 0.75 - r^2 : max(0.0, 1.5 - r)^2 / 2
            end
        end
        n .= vec(sum(W; dims = 2)) ./ 4
        p .= p0 .* n .^ gamma
        mul!(E, D, p)
        E .= -E ./ n
        mul!(a, transpose(W), E)
    end
    @test abs(sum(n) - m) <= 16eps(Float64) * m
    project(values) = -2dot(values .- 1, cosine) / (m * A)
    value = project(n)
    # Additional perturbation at measurement only, after the last field.
    final_rounding = project(Float64.(Float32.(n))) - value
    c = sqrt(p0 * gamma)
    signed = value - sinpi(c / 2) / c
    if T === Float64
        tag = "(T = Float64, g = $g, n = $m,"
        for filename in ("acoustic641.txt", "acoustic6.txt")
            line = only(filter(startswith(tag), readlines(joinpath(@__DIR__, filename))))
            device = parse(Float64, only(match(r"density = ([^,]+)", line).captures))
            @test abs(device - value) < 1e-9
        end
    end
    return (; signed, final_rounding)
end

# A constant integer guide on this equal-spacing mesh also permits
# centred differences between i-b, i, i+b. Its positive heat form is
# the sum of the axis and guide first-difference energies.
function directional(T, b, D, m)
    wave = cospi.(2 .* (0:m-1) ./ m)
    dx = 4 / m
    B = sum(b[1:D])
    scale = (3 / 16) / sum(abs2, b)
    target = (pi / 2)^2 * (D / 16 + scale * B^2)
    p = Float64.(T.(1 .+ wave ./ 4))
    second(j) = (circshift(p, j) - p) + (circshift(p, -j) - p)
    rate = (D / 16 * second(1) + scale * second(B)) / dx^2
    symbol = 4 / dx^2 * (D / 16 * sinpi(1 / m)^2 + scale * sinpi(B / m)^2)
    @test abs(sum(rate)) <= 8eps(Float64) * m
    @test sum(p .* rate) <= 0
    @test maximum(abs, rate + symbol / 4 * wave) <= 4D * eps(T) / dx^2
    diagonal = D / 16 + scale * sum(abs2, b[1:D])
    mixed = scale * (B^2 - sum(abs2, b[1:D]))
    paired = (diagonal * second(1) + mixed / 4 * second(2)) / dx^2
    error(r) = maximum(abs, r + target / 4 * wave)
    return (; proposal = error(rate), original = error(paired))
end

println((; julia = VERSION, threads = Threads.nthreads(), blas = BLAS.get_num_threads()))
@testset "Independent perturbations" begin
    @testset "Acoustic $g, input $T" for g in (4 / 3, 5 / 3, 3.0), T in (Float64, Float32)
        for policy in (T === Float64 ? (:full,) : (:full, :last, :drift, :carry))
            coarse, fine = map(m -> density_response(m, g, T, policy), (32, 64))
            order = log2(abs(coarse.signed / fine.signed))
            println((; T, g, policy, coarse, fine, order))
            @test order > 1.7
            @test abs(fine.signed) < 0.003
        end
    end
    @testset "Guide $b, D=$D, $T" for T in (Float32, Float64), b in ((1, -2, 3), (1, 2, 3)), D = 1:3
        values = map(m -> directional(T, b, D, m), (8, 16, 32))
        e = getproperty.(values, :proposal)
        ratio = e ./ getproperty.(values, :original)
        orders = log2.(e[1:2] ./ e[2:3])
        println((; T, b, D, e, ratio, orders))
        @test all(1.8 .< orders .< 2.2)
    end
end
