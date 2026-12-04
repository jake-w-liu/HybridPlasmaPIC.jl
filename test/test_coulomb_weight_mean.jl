module TestCoulombWeightMean
using HybridPlasmaPIC, Random, Test
const H = HybridPlasmaPIC

# Exact rational mean of the max-normalized weights. Equal native inputs are
# counted first, which keeps large sparse populations inexpensive without
# reusing the implementation's accumulation order or accumulator.
function exact_mean(weights)
    scale = maximum(weights)
    counts = Dict{eltype(weights),Int}()
    for weight in weights
        normalized = weight / scale
        counts[normalized] = get(counts, normalized, 0) + 1
    end
    return sum(Rational{BigInt}(value) * count for (value, count) in counts) / length(weights)
end

function population_weights(::Type{T}, n, pattern) where {T}
    w = ones(T, n)
    if pattern === :sparse
        fill!(w, zero(T))
        w[1] = one(T)
    elseif pattern === :mixed
        for i in eachindex(w)
            w[i] = T(mod(i, 7)) / T(8)
        end
        w[1] = one(T)
    elseif pattern === :collective
        fill!(w, eps(one(T)) / T(4))
        w[1] = one(T)
    elseif pattern === :subnormal
        fill!(w, nextfloat(zero(T)))
        w[1] = one(T)
    elseif pattern === :large
        fill!(w, floatmax(T) / T(8))
        for i = 2:2:n
            w[i] /= T(8)
        end
    end
    return w
end

@testset "Compensated population means preserve count and small contributions" begin
    # Hardware floats share one Float64 compensated accumulator; Float16 counts
    # straddle its exact-integer (2048) and overflow (65504) limits. BigFloat has
    # its own MPFR accumulator.
    for T in (Float16, Float64, BigFloat)
        counts = T === BigFloat ? (3, 129) : (2, 2049, 65505, 65537)
        # The minimum BigFloat subnormal has a huge default binary exponent;
        # exact-rational materialization of it is outside this hardware repair.
        patterns =
            T === BigFloat ? (:uniform, :sparse, :mixed, :collective) :
            (:uniform, :sparse, :mixed, :collective, :subnormal, :large)
        for n in counts, pattern in patterns
            weights = population_weights(T, n, pattern)
            target = exact_mean(weights)
            for input in (weights, reverse(weights), shuffle(MersenneTwister(471), weights))
                mean = H._coulomb_normalized_mean(input, maximum(input))
                A = promote_type(T, Float64)
                @test mean isa A
                @test isfinite(mean) && mean > zero(mean)
                @test abs(Rational{BigInt}(mean) - target) <=
                      4Rational{BigInt}(eps(one(A))) * target
                pattern === :uniform && @test mean == one(A)
            end
        end
    end
end

struct SparseWeights{T} <: AbstractVector{T}
    n::Int
end
Base.size(w::SparseWeights) = (w.n,)
Base.IndexStyle(::Type{<:SparseWeights}) = IndexLinear()
function Base.getindex(w::SparseWeights{T}, i::Int) where {T}
    @boundscheck checkbounds(w, i)
    return i == 1 ? one(T) : zero(T)
end

@testset "Population mean remains wider than sparse Float16 storage" begin
    n = 2^25 + 1
    mean = H._coulomb_normalized_mean(SparseWeights{Float16}(n), Float16(1))
    @test mean === 1.0 / n
    @test mean > 0 && iszero(Float16(mean))
end

mutable struct MeanRNG{T} <: AbstractRNG
    draw::T
    events::Vector{Symbol}
end
Random.shuffle!(rng::MeanRNG, values::AbstractVector) = (push!(rng.events, :shuffle); values)
for T in (Float16, Float32, Float64, BigFloat)
    @eval Random.randn(rng::MeanRNG, ::Type{$T}) = (push!(rng.events, :normal); $T(rng.draw))
    @eval Random.rand(rng::MeanRNG, ::Type{$T}) = (push!(rng.events, :uniform); zero($T))
end

# Expected pair velocities for a unit relative velocity along x with Gaussian
# tangent δ (φ = 0), or the isotropic cosθ = -1 swap when the variance exceeds one.
function pair_update(variance, draw, prec)
    return setprecision(BigFloat, prec) do
        if variance > 1
            ((BigFloat(1), BigFloat(0), BigFloat(0)), (BigFloat(0), BigFloat(0), BigFloat(0)))
        else
            tangent = sqrt(BigFloat(variance)) * BigFloat(draw)
            x = tangent^2 / (1 + tangent^2)
            z = -tangent / (1 + tangent^2)
            ((x, zero(x), z), (1 - x, zero(x), -z))
        end
    end
end

# Relative 32eps(T) accuracy, or correct rounding of a target near zero.
function within(actual, target, T)
    bound = max(BigFloat(32eps(T)) * abs(target), BigFloat(eps(T(target))) / 2)
    return abs(BigFloat(actual) - target) <= bound
end

@testset "Wide sparse mean composes with scaled sampler and complete update" begin
    # Each hardware type has its own complete-update branch (Float32 widened,
    # Float64 compensated, Float16 exact).
    for T in (Float16, Float32, Float64), power in (25, 60), strong in (false, true)
        mean = 2.0 / ((Int(1) << power) + 1)
        rate = strong ? one(T) : ldexp(one(T), T === Float16 ? -24 : T === Float32 ? -80 : -500)
        variance = Rational{BigInt}(rate)^2 / Rational{BigInt}(mean)
        sample = H._coulomb_sample_increment(
            -one(T),
            zero(T),
            zero(T),
            one(T),
            rate * rate,
            one(T),
            mean,
            T(0.001),
            2T(pi),
            MeanRNG(one(T), Symbol[]),
            (rate, rate),
        )
        @test sample.isotropic == (variance > 1)
        a, b = H._coulomb_complete_update(
            (zero(T), zero(T), zero(T)),
            (one(T), zero(T), zero(T)),
            one(T),
            one(T),
            one(T),
            sample,
        )
        expected = pair_update(variance, 1, 4096)
        for (actual, target) in zip((a..., b...), (expected[1]..., expected[2]...))
            @test isfinite(actual)
            @test within(actual, target, T)
        end
    end
end

@testset "Public collision uses the whole-population mean" begin
    # Counts beyond Float16's exact-integer range, uniform and sparse weights.
    for T in (Float16, Float32, Float64),
        n in (4098, 65538),
        pattern in (:uniform, :sparse),
        draw in (zero(T), T(0.5))

        ps = ParticleSet{1,T}(n)
        ps.v[1][2] = one(T)
        if pattern === :sparse
            fill!(ps.weight, zero(T))
            ps.weight[1:2] .= one(T)
        end
        gc = pattern === :uniform ? T(0.5) : T(0.001)
        variance = Rational{BigInt}(gc) * Rational{BigInt}(gc) / exact_mean(ps.weight)
        @test 0 < variance < 1
        expected = pair_update(variance, draw, 256)
        rng = MeanRNG(draw, Symbol[])
        before = map(copy, ps.v)
        @test collide_coulomb!(ps, gc, gc; rng, index_work = zeros(Int, n)) === ps
        @test rng.events == [:shuffle, :normal, :uniform]
        if iszero(draw)
            @test isequal(ps.v, before)
        else
            @test all(within(ps.v[c][p], expected[p][c], T) for p = 1:2, c = 1:3)
            @test all(c -> all(iszero, @view ps.v[c][3:end]), 1:3)
        end
    end
end

@testset "Normalization failures leave particles, RNG and caller scratch untouched" begin
    ps = ParticleSet{1,Float64}(4)
    ps.v[1][2] = 1.0
    ps.weight .= (floatmax(Float64), nextfloat(0.0), 0.0, 1.0)
    before = deepcopy(ps)
    work = ntuple(_ -> fill(-7.0, 4), 3)
    indices = fill(-3, 4)
    rng = MeanRNG(1.0, Symbol[])
    @test_throws ArgumentError collide_coulomb!(ps, 1.0, 1.0; rng, work, index_work = indices)
    @test isequal(ps.v, before.v) && isequal(ps.weight, before.weight)
    @test isempty(rng.events)
    @test all(v -> all(==(-7.0), v), work) && all(==(-3), indices)
    # An all-zero population has no collision partners: a no-op without draws.
    fill!(ps.weight, 0.0)
    @test collide_coulomb!(ps, 1.0, 1.0; rng, work, index_work = indices) === ps
    @test isempty(rng.events) && isequal(ps.v, before.v)
end

original_precision = precision(BigFloat)
@testset "Coarse BigFloat population mean follow-up" begin
    for prec in (4, 16), multiple in (1, 4)
        setprecision(BigFloat, prec) do
            n = multiple * (1 << prec)
            ps = ParticleSet{1,BigFloat}(n)
            ps.v[1][2] = 1
            rng = MeanRNG(zero(BigFloat), Symbol[])
            before = map(copy, ps.v)
            mean = H._coulomb_normalized_mean(ps.weight, BigFloat(1))
            collide_coulomb!(ps, BigFloat(1), BigFloat(1); rng, index_work = zeros(Int, n))
            @test mean == 1
            @test rng.events == [:shuffle, :normal, :uniform]
            @test isequal(ps.v, before)
        end
    end
    @test precision(BigFloat) == original_precision
end

initial = (precision(BigFloat), rounding(BigFloat))
@testset "Local accumulator precision, independent means and rounding settings" begin
    modes = (RoundNearest, RoundToZero, RoundDown, RoundUp, RoundFromZero)
    for prec in (4, 53, 256), mode in modes
        setprecision(BigFloat, prec) do
            setrounding(BigFloat, mode) do
                for n in (3, 1024), pattern in (:mixed, :tiny, :uniform)
                    w =
                        pattern === :mixed ? [BigFloat(mod(i, 7)) / 8 for i = 1:n] :
                        pattern === :tiny ? fill(eps(BigFloat) / 4, n) : ones(BigFloat, n)
                    w[1] = 1
                    target = exact_mean(w)
                    for input in (w, reverse(w))
                        mean = H._coulomb_normalized_mean(input, maximum(w))
                        @test isfinite(mean) && mean > 0 && precision(mean) == prec
                        @test abs(Rational{BigInt}(mean) - target) <=
                              4Rational{BigInt}(eps(BigFloat)) * target
                        @test (precision(BigFloat), rounding(BigFloat)) == (prec, mode)
                    end
                end
            end
        end
    end
    @test (precision(BigFloat), rounding(BigFloat)) == initial
end

@testset "Exact integer divisor survives compact MPFR count range" begin
    original = (
        ccall((:mpfr_get_emin, Base.MPFR.libmpfr), Clong, ()),
        ccall((:mpfr_get_emax, Base.MPFR.libmpfr), Clong, ()),
    )
    try
        @test ccall((:mpfr_set_emin, Base.MPFR.libmpfr), Cint, (Clong,), -20) == 0
        @test ccall((:mpfr_set_emax, Base.MPFR.libmpfr), Cint, (Clong,), 4) == 0
        for p in (4, 256)
            setprecision(BigFloat, p) do
                w = zeros(BigFloat, 128)
                w[1:2] .= 1
                @test !isfinite(BigFloat(length(w)))
                @test H._coulomb_normalized_mean(w, BigFloat(1)) == ldexp(BigFloat(1), -6)
            end
        end
    finally
        ccall((:mpfr_set_emin, Base.MPFR.libmpfr), Cint, (Clong,), original[1])
        ccall((:mpfr_set_emax, Base.MPFR.libmpfr), Cint, (Clong,), original[2])
    end
    @test (
        ccall((:mpfr_get_emin, Base.MPFR.libmpfr), Clong, ()),
        ccall((:mpfr_get_emax, Base.MPFR.libmpfr), Clong, ()),
    ) == original
end

end
