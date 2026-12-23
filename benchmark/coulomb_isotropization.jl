# P02: how fast Coulomb collisions make the temperatures of one species equal.
#
# The particles start with the temperature `across` along x and y and `along` in z. The variance
# of a pair with the relative speed g and the larger weight w is C*w/g^3. Two references:
#
# 1. The mean change of the temperature along z in one step of any length is an integral over
#    the relative velocity of a pair, computed here by quadrature.
# 2. For short steps this must approach the rate of the NRL Plasma Formulary for two temperatures.
#
# The gates were fixed before the first run: each measured mean lies within 4 standard errors of
# the integral, its standard error is at most 4% of it, and an integral with a rate that is 20%
# too high is refused by the same rule wherever C <= 0.3. The error of the short-step limit falls
# at least five times for each ten times shorter step.
#
#   julia --project=. benchmark/coulomb_isotropization.jl
using HybridPlasmaPIC, LinearAlgebra, Printf, Random, Statistics

const CELLS, PER_CELL, SEEDS = 512, 1024, 64
const PAIRS_OF_TEMPERATURES = ((4.0, 1.0), (1.0, 4.0))
const LIGHT = 1 / 8

# Points and weights of Gauss and Legendre on [0, 1].
function gauss(n)
    values, vectors = eigen(SymTridiagonal(zeros(n), [k / sqrt(4k^2 - 1) for k = 1:n-1]))
    return (values .+ 1) ./ 2, vectors[1, :] .^ 2
end

# The mean squared sine of the angle, whose half has a normal tangent up to the variance one.
function mean_square_sine(variance)
    variance > 1 && return 2 / 3
    draws = range(-9, 9; length = 1001)
    return sum(draws) do z
        square = variance * z^2
        exp(-z^2 / 2) / sqrt(2pi) * step(draws) * 4square / (1 + square)^2
    end
end

# The mean of g_z^2 after a collision minus that before it, for particles of unit mass.
function pair_change(C, across, along)
    points, weights = gauss(40)
    largest, jump = 14 * sqrt(2 * max(across, along)), cbrt(C)
    normalization = (4pi)^1.5 * across * sqrt(along)
    function integrand(g)
        angular = sum(zip(points, weights)) do (cosine, weight)
            exponent = g^2 * ((1 - cosine^2) / across + cosine^2 / along) / 4
            weight * exp(-exponent) * (1 - 3cosine^2)
        end
        return 2pi * g^4 * angular / normalization * mean_square_sine(C / g^3)
    end
    # The law changes at `jump`. Beyond it the panels grow with the distance from there.
    ends = [0; jump / 2; jump; jump .+ (largest - jump) .* exp10.(range(-6, 0; length = 40))]
    return sum(1:length(ends)-1) do k
        width = ends[k+1] - ends[k]
        width * sum(zip(points, weights)) do (x, weight)
            weight * integrand(ends[k] + width * x)
        end
    end
end

# The mean change of the temperature along z. Half of the particles have the weight one and half
# of them `light`. The weights of a pair enter as their product over the larger one.
function mean_change(C, across, along, light)
    half = PER_CELL ÷ 2
    alike = (half - 1) / (PER_CELL - 1) / 4
    unlike = 1 / 2 * half / (PER_CELL - 1)
    kinds = ((2alike, 1.0, 1.0), (2alike, light, light), (2unlike, 1.0, light))
    pairs = sum(kinds) do (share, larger, smaller)
        share * smaller * pair_change(C * larger, across, along)
    end
    # A pair changes the sum of v_z^2 by half the change of g_z^2.
    return pairs / 2 / (1 + light)
end

# The limit of short steps for equal weights, per unit of C.
function formulary(across, along)
    A = across / along - 1
    root = sqrt(abs(A))
    ratio = (A > 0 ? atan(root) : atanh(root)) / root
    rate = 2sqrt(pi) / 8pi / along^1.5 / A^2 * (-3 + (A + 3) * ratio)
    return 2rate * (across - along)
end

function measure(C, across, along, light)
    grid, count = FourierGrid((CELLS,), (1.0,)), CELLS * PER_CELL
    ps = ParticleSet{1,Float64}(count; q = 1, m = 1)
    for p = 1:count
        ps.x[1][p] = (mod(p - 1, CELLS) + 1 / 2) / CELLS
        ps.weight[p] = p <= count ÷ 2 ? 1 : light
    end
    workspace = CoulombCollisionWorkspace((ps,), grid)
    # The logarithm makes the factor (q^2)^2*logLambda/(8pi*epsilon0^2*mu^2) one.
    settings = (; epsilon0 = 1, coulomb_log = 2pi, u_floor = 1e-9, workspace)
    weight_to_number = 1 / CELLS / (PER_CELL - 1)
    temperature() = sum(p -> ps.weight[p] * ps.v[3][p]^2, 1:count) / sum(ps.weight)
    return map(1:SEEDS) do seed
        rng = Xoshiro(seed)
        foreach((v, T) -> v .= sqrt(T) .* randn!(rng, v), ps.v, (across, across, along))
        before = temperature()
        collide_coulomb!((ps,), grid, C; settings..., weight_to_number, rng)
        temperature() - before
    end
end

function main()
    failed = String[]
    gate(name, passed) = passed || push!(failed, name)
    for (across, along) in PAIRS_OF_TEMPERATURES
        gaps = map((1e-1, 1e-2, 1e-3, 1e-4)) do C
            exact = mean_change(C, across, along, 1.0) / C
            gap = exact / formulary(across, along) - 1
            @printf("T %g/%g  C %.0e  integral / NRL limit - 1", across, along, C)
            @printf(" = %+.2e\n", gap)
            abs(gap)
        end
        gate("limit of T $across/$along", all(5 .* gaps[2:end] .<= gaps[1:end-1]))
    end
    for (across, along) in PAIRS_OF_TEMPERATURES, light in (1.0, LIGHT), C in (3, 1, 0.3, 0.1, 0.03)
        changes = measure(C, across, along, light)
        exact, wrong = map(factor -> mean_change(factor * C, across, along, light), (1, 1.2))
        value, noise = mean(changes), std(changes) / sqrt(SEEDS)
        apart(reference) = abs(value - reference) / noise
        @printf("T %g/%g  weights 1 and %-5g  C %-4g", across, along, light, C)
        @printf("  measured %+.6f +- %.6f  exact %+.6f", value, noise, exact)
        @printf("  apart %.2f, control %.2f\n", apart(exact), apart(wrong))
        name = "T $across/$along, weight $light, C $C"
        gate(name, apart(exact) <= 4)
        gate("resolution of $name", noise <= 0.04 * abs(exact))
        C <= 0.3 && gate("control of $name", apart(wrong) > 4)
    end
    isempty(failed) || error("failed: " * join(failed, "; "))
    println("all gates passed")
    return nothing
end

main()
