# The transfer between two levels of cells, against exact fractions.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = H._exact_rational
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

# The error of a rounded number, as a part of the allowed one.
function rounding_error(x::T, exact, mode = RoundNearest) where {T}
    iszero(exact) && return iszero(x) ? 0.0 : Inf
    size, bits = abs(exact), precision(T)
    if isinf(x)
        limit = Q(floatmax(T)) + Q(eps(floatmax(T))) / 2
        return sign(x) == sign(exact) && size >= limit ? 0.0 : Inf
    end
    power = ndigits(numerator(size); base = 2) - ndigits(denominator(size); base = 2)
    size < big(2 // 1)^power && (power -= 1)
    unit = big(2 // 1)^(power - bits + 1)
    T === BigFloat || (unit = max(unit, Q(nextfloat(zero(T)))))
    error = (Q(x) - exact) / unit
    mode === RoundNearest && return Float64(2abs(error))
    side = mode === RoundDown ? -error : mode === RoundUp ? error : -sign(exact) * error
    return 0 <= side < 1 ? 0.0 : Inf
end

# Numbers at both ends of the range and next to one, and some with any bits.
function numbers(::Type{T}) where {T}
    small, large, unit = nextfloat(zero(T)), floatmax(T), one(T)
    ends = [small, 3small, prevfloat(floatmin(T)), floatmin(T), nextfloat(floatmin(T))]
    ones = [eps(T) / 4, eps(T) / 2, prevfloat(unit), unit, nextfloat(unit), 3unit]
    return [0; ends; ones; large ./ T[8, 2, 1]]
end
function draw(rng, ::Type{T}, count) where {T}
    bits = T === Float16 ? UInt16 : UInt64
    any_bits() = (x = reinterpret(T, rand(rng, bits)); isfinite(x) ? x : any_bits())
    chosen() = rand(rng, (-1, 1)) * rand(rng, numbers(T))
    return [rand(rng) < 0.2 ? any_bits() : chosen() for _ = 1:count]
end

function transferred_exactly(u, mode = RoundNearest)
    exact, n = Q.(u), length(u)
    # The slope is one-sided in the first and the last cell.
    change(i) = (exact[min(i + 1, n)] - exact[max(i - 1, 1)]) / (i in (1, n) ? 4 : 8)
    children = [exact[i] + side * change(i) for i = 1:n for side in (-1, 1)]
    curvature = [exact[i-1] - 2exact[i] + exact[i+1] for i = 2:(n-1)]
    fine, coarse = AMRGrid(u, one(eltype(u))), AMRGrid(similar(u, n ÷ 2), 2one(eltype(u)))
    @test restrict!(coarse, fine) === coarse
    check(x, e) = rounding_error(x, e, mode)
    @test all(<=(1), map(check, refine(fine).u, children))
    @test all(<=(1), map(check, coarse.u, (exact[1:2:n] .+ exact[2:2:n]) ./ 2))
    found = [H._amr_second_difference(u, i) for i = 2:(n-1)]
    @test all(<=(1), map(check, found, curvature))
    @test refine_flags(u, 0) == [false; .!iszero.(curvature); false]
    return [refine(fine).u; coarse.u; found]
end

@testset "All transfers round exact values once in $T" for T in (Float16, Float64)
    rng = Xoshiro(1)
    foreach(_ -> transferred_exactly(draw(rng, T, 6)), 1:300)
    foreach(_ -> transferred_exactly(draw(rng, T, 2)), 1:50)
end

const MODES = (RoundNearest, RoundDown, RoundUp, RoundToZero)
@testset "Extended numbers keep their stored digits, $mode" for mode in MODES
    rng, bits = Xoshiro(2), 24
    for stored in (bits, 256)
        samples = setprecision(BigFloat, stored) do
            small = big(2.0)^(3 - stored)
            pool = [0; small; 8small; 1; 1 + small; 1 - small; 5; randn(rng, 3)]
            [rand(rng, pool, 6) .* rand(rng, (-1, 1), 6) for _ = 1:50]
        end
        for u in samples
            setprecision(BigFloat, bits) do
                setrounding(BigFloat, mode) do
                    @test all(x -> precision(x) == bits, transferred_exactly(u, mode))
                    @test (precision(BigFloat), rounding(BigFloat)) == (bits, mode)
                end
            end
        end
    end
end

@testset "The curvature of whole numbers cannot overflow" begin
    for T in (UInt8, Int64, UInt128)
        high, low = big(typemax(T)), big(typemin(T))
        u = T[high, low, high]
        @test H._amr_second_difference(u, 2) == 2 * (high - low)
        @test refine_flags(u, 0) == [false, true, false]
    end
    @test AMRGrid([1, 2, 3], 0.5).u isa Vector{Float64}
    @test refine_flags([1 // 3, 2 // 3, 1 // 1, 0 // 1], 0) == [false, false, true, false]
    # The curvature must exceed the threshold.
    @test refine_flags([0.0, 1.0, 0.0], prevfloat(2.0)) == [false, true, false]
    @test !any(refine_flags([0.0, 1.0, 0.0], 2))
    @test map(n -> refine_flags(zeros(n), 0), 0:2) == map(falses, 0:2)
end

@testset "Values that are not finite reach only their neighbors" begin
    fine = refine(AMRGrid([1.0, Inf, 3.0], 1.0)).u
    @test fine == [-Inf, Inf, Inf, Inf, Inf, -Inf]
    @test refine_flags([0, NaN, 0, 0, Inf, 0], 0) == [false, false, false, true, true, false]
    coarse = AMRGrid(zeros(3), 1.0)
    restrict!(coarse, AMRGrid([Inf, Inf, Inf, -Inf, NaN, 1], 0.5))
    @test isequal(coarse.u, [Inf, NaN, NaN])
    @test isequal(refine(AMRGrid([-0.0], 1.0)).u, [-0.0, 0.0])
end

@testset "The center of a cell is rounded once in $T" for T in (Float16, Float64)
    rng, last = Xoshiro(3), 2^(precision(T) - 1)
    places = [-1; 0; 1; 2; 1025; 2049; -last; 1 - last; last; last + 1; typemin(Int); typemax(Int)]
    for _ = 1:200
        x0, dx = draw(rng, T, 2)
        iszero(dx) && continue
        g, i = AMRGrid(T[0], abs(dx); x0), rand(rng, places)
        @test rounding_error(cell_center(g, i), Q(x0) + (2big(i) - 1) * Q(abs(dx)) / 2) <= 1
    end
    g = AMRGrid(T[0, 0], T(1 / 2); x0 = 3)
    for I in (UInt8, Int128, BigInt)
        @test cell_center(g, I(2)) isa promote_type(T, I)
        @test cell_center(g, I(2)) == 3.75
    end
end

@testset "Ordinary transfers need no memory" begin
    coarse = AMRGrid(randn(Xoshiro(4), 64), 1.0)
    fine = refine(coarse)
    @test (ncells(fine), effective_resolution(fine), fine.x0) == (128, 0.5, 0)
    @test allocations(prolong!, fine, coarse) == allocations(restrict!, coarse, fine) == 0
    @test allocations(cell_center, coarse, 7) == 0
end

@testset "Refused input" begin
    coarse = AMRGrid([1.0, 2.0], 1.0; x0 = 3.0)
    level(n, dx, x0) = AMRGrid(zeros(n), dx; x0)
    check_inputs(
        "requires at least one cell" => () -> AMRGrid(Float64[], 1.0),
        "AMRGrid dx must be finite and positive" => () -> AMRGrid([1.0], 0),
        "AMRGrid x0 must be finite" => () -> AMRGrid([1.0], 1; x0 = Inf),
        "threshold must be finite and >= 0" => () -> refine_flags([1.0], -1),
        "threshold must be finite and >= 0" => () -> refine_flags([1.0], NaN),
        "fine must have 2*2 = 4 cells" => () -> prolong!(level(3, 0.5, 3), coarse),
        "must have the same x0" => () -> prolong!(level(4, 0.5, 0), coarse),
        "fine dx must equal coarse dx / 2" => () -> restrict!(coarse, level(4, 1, 3)),
    )
    @test coarse.u == [1, 2]
end
