# Julia 1.13.5, standard libraries only. Read the saved MPI observations,
# reconstruct the refinement errors with dense matrix solves, and compare.
using LinearAlgebra, Random, Test

# Complex transverse pairs z + i x. Each layer translates rigidly in x and z.
# Its velocity is parallel to the sampled magnetic field, so there is no
# longitudinal force. G maps nodal fields to the planes in increasing y.
function dense(n, offsets, sign, steps; limit = :none)
    D = zeros(n, n)
    for j = 1:n, k = 1:n
        j == k && continue
        D[j, k] = (π / 8) * (iseven(j - k) ? 1 : -1) / sinpi((j - k) / n)
    end
    m = length(offsets)
    layers = offsets
    weights = fill(1 / m, m)
    if limit == :markers
        # Two-point Gauss integration is exact for a product of two
        # linear CIC weights. Keep the original offsets as passive probes.
        layers = [offsets; (1 - inv(sqrt(3))) / 2; (1 + inv(sqrt(3))) / 2]
        weights = [zeros(m); 0.5; 0.5]
    end
    N = length(layers) * n
    G = zeros(N, n)
    if limit == :space
        # Evaluate the band-limited field exactly half a cell ahead.
        G .= exp((4 / n) * D)
    else
        for (s, a) in enumerate(layers), k = 1:n
            p = n * (s - 1) + k
            G[p, k], G[p, mod1(k + 1, n)] = 1 - a, a
        end
    end
    e, b, v = 1:n, (n+1):2n, (2n+1):(2n+N)
    M = zeros(ComplexF64, 2n + N, 2n + N)
    M[e, b] .= 4im * D
    M[b, e] .= -im * D
    M[e, v] .= transpose(G) * Diagonal(repeat(weights; inner = n))
    M[v, e] .= -G
    initial = zeros(ComplexF64, size(M, 1))
    initial[e] .= cis.(sign * 2π * (0:(n-1)) / n)
    if limit == :time
        final = exp(M) * initial
    else
        advance = (I - M / (2steps)) \ (I + M / (2steps))
        final = advance^steps * initial
    end
    return final[e], final[b], final[first(v):(2n+m*n)]
end

function reference(axis, level, sign)
    n = axis == :space ? level : 9
    m = axis == :markers ? level : 1
    steps = axis == :time ? level : 4
    offsets = [(j - 0.5) / m for j = 1:m]
    evolved = dense(n, offsets, sign, steps)
    target = dense(n, offsets, sign, steps; limit = axis)
    return [norm(x - y, Inf) for (x, y) in zip(evolved, target)]
end

function sampled_response(offsets; limit = :none)
    E, _, _ = dense(9, offsets, 1, 1; limit)
    # The first node has unit opening field. The vacuum part cancels
    # when subtracting the response of the continuous distribution.
    return 4(1 - real(E[1])) / (1 + real(E[1]))
end

numbers(s) = parse.(Float64, split(s, ", "))
# Compare every shared numerical result and solver count. Only the second
# driver prints the five individual work terms, in addition to their error.
function numerical_rows(lines)
    return [
        replace(line, r", signed = \([^)]+\)" => "", r", duration = .*" => "") for
        line in lines if occursin(r"^\((n|axis|m|rms) = ", line)
    ]
end
@testset "Dense midpoint and continuous limits" begin
    BLAS.set_num_threads(1)
    uniform = sampled_response([0.5]; limit = :markers)
    sampled = Dict(
        m => [sampled_response(rand(Xoshiro(340000 + 100m + j), m)) - uniform for j = 1:48] for
        m in (1, 4, 16)
    )
    for ranks in (2, 4, 8)
        lines = readlines(joinpath(@__DIR__, "ranks-$ranks.txt"))
        before = readlines(joinpath(@__DIR__, "before-$ranks.txt"))
        @test numerical_rows(lines) == numerical_rows(before)
        @test count(startswith("(n = "), lines) == 164
        @test count(startswith("(axis = "), lines) == 14
        worst = noise = 0.0
        for sign in (-1, 1),
            (axis, levels) in ((:time, (4, 8, 16)), (:space, (9, 17, 33)), (:markers, (1, 2, 4, 8)))

            expected = map(level -> reference(axis, level, sign), levels)
            for i = 2:length(levels)
                prefix = "(axis = :$axis, sign = $sign, level = $(levels[i]), errors = "
                line = only(filter(startswith(prefix), lines))
                pair = match(r"errors = \(\(([^)]+)\), \(([^)]+)\)\)", line)
                for j = 1:2
                    residual = norm(numbers(pair[j]) - expected[i+j-2], Inf)
                    @test residual <= 2e-7
                    worst = max(worst, residual)
                end
            end
        end
        for m in (1, 4, 16)
            line = only(filter(startswith("(m = $m, deviations = ["), lines))
            observed = numbers(match(r"deviations = \[([^\]]+)\]", line)[1])
            residual = norm(observed - sampled[m], Inf)
            @test residual <= 2e-7
            noise = max(noise, residual)
        end
        println((; ranks, worst, noise))
    end
end
