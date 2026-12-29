module WaterbagNoise
using Test, Random, LinearAlgebra
include("waterbag.jl")
const W = Waterbag
const M = 8
const dt = 1 / 32
const theta = 2pi / M
const nu = (sin(1.5theta) + 5sin(0.5theta)) / (4theta)
const blocks = (260001:260064, 261001:261064)
const counts = (4, 16, 64)

function initial(K, seed)
    rng = Xoshiro(seed)
    return [W.A * cospi(2 * (j - 0.5) / M) + W.halfwidth * (2rand(rng) - 1) for j = 1:M, _ = 1:K]
end
function exact(K)
    a, c = W.halfwidth, W.light
    p = c * sqrt(W.alpha)
    variance = 0.0
    mu = 0.0im
    for j = 1:M
        shift = W.A * cospi(2 * (j - 0.5) / M)
        hi, lo = shift + a, shift - a
        m1 = c^2 * (W.gammaof(hi) - W.gammaof(lo)) / (2a)
        m2 = c^2 * (1 - p / (2a) * (atan(hi / p) - atan(lo / p)))
        variance += m2 - m1^2
        mu += m1 * cispi(-2 * (j - 0.5) / M)
    end
    return (; mu = mu * (2nu / M), variance = variance * (2nu / M)^2 / K)
end
function slope(u)
    K = size(u, 2)
    return 2nu / (M * K) *
           sum(u[j, k] / W.gammaof(u[j, k]) * cispi(-2 * (j - 0.5) / M) for j = 1:M, k = 1:K)
end
function sample(K, seed)
    u = initial(K, seed)
    speed = vec(u ./ W.gammaof.(u))
    w = fill(1.0 / K, K)
    r = fill(0.5, K)
    x, acc = zeros(1, M * K), zeros(M, K)
    stencil, start = zeros(4, M * K), zeros(Int, M * K)
    E, rho = zeros(M), zeros(M)
    G = W.plane_kernel(1, M)
    function force!()
        W.force!(acc, E, rho, x, stencil, start, w, r, G, 1, M)
        return W.mode(E)
    end
    analytic = slope(u)
    h = 2.0^-16
    x[:] .= h .* speed
    plus = force!()
    x[:] .= (-h) .* speed
    minus = force!()
    derivative_error = abs((plus - minus) / (2h) - analytic)
    fill!(x, 0.0)
    @assert abs(force!()) < 1e-12
    for _ = 1:32
        u .+= (dt / 2) .* acc
        for p in eachindex(u)
            x[p] += dt * u[p] / W.gammaof(u[p])
        end
        force!()
        u .+= (dt / 2) .* acc
    end
    return (; analytic, final = W.mode(E), derivative_error)
end
function std(z)
    mu = sum(z) / length(z)
    return sqrt(sum(x -> abs2(x - mu), z) / (length(z) - 1))
end
function report(samples)
    n = length(first(samples))
    exponent(a) = log(std(first(a)) / std(last(a))) / log(last(counts) / first(counts))
    jk = [exponent(map(z -> z[eachindex(z).!=i], samples)) for i = 1:n]
    return (;
        sigma = map(std, samples),
        exponent = exponent(samples),
        se = (n - 1) / sqrt(n) * std(jk),
    )
end
function controls()
    @testset "Analytic derivative and stochastic loading" for seeds in blocks
        runs = map(K -> [sample(K, seed) for seed in seeds], counts)
        discrepancy = maximum(maximum(x.derivative_error for x in r) for r in runs)
        initial_slope = report(map(r -> getproperty.(r, :analytic), runs))
        final = report(map(r -> getproperty.(r, :final), runs))
        expected = map(K -> sqrt(exact(K).variance), counts)
        println((; seeds, counts, discrepancy, expected, initial_slope, final))
        @test discrepancy < 1e-8
        @test all(x -> isfinite(x) && x > 0, final.sigma)
    end
end
end
if abspath(PROGRAM_FILE) == @__FILE__
    WaterbagNoise.controls()
end
