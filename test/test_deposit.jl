# Deposition/gather benchmarks DEP-001..005 plus deposit/gather adjoint
# consistency. Oracles: partition of unity, exact weight sum, linear-field
# reproduction, translation symmetry, and the N^{-1/2} noise law. NGP tie
# translation lives in test_ngp_boundaries.jl.

using HybridPlasmaPIC, Test, LinearAlgebra, Random, Statistics

struct OffsetTestVector{T,V<:AbstractVector{T}} <: AbstractVector{T}
    data::V
    first_index::Int
end

Base.size(v::OffsetTestVector) = size(v.data)
Base.axes(v::OffsetTestVector) = (v.first_index:(v.first_index+length(v.data)-1),)
Base.IndexStyle(::Type{<:OffsetTestVector}) = IndexLinear()
Base.getindex(v::OffsetTestVector, i::Int) = v.data[i-v.first_index+1]
Base.setindex!(v::OffsetTestVector, x, i::Int) = (v.data[i-v.first_index+1] = x)

@testset "DEP-001 partition of unity" begin
    for shape in (NGP(), CIC(), TSC(), PCS()), s in range(-2.3, 5.7; length = 41)
        @test sum(HybridPlasmaPIC._stencil1d(shape, s)[2]) ≈ 1
    end
end

# The global deposit sum (DEP-001 on the grid) is implied by DEP-002.
@testset "DEP-002 global particle number" begin
    for D = 1:3, shape in (NGP(), CIC(), TSC(), PCS())
        g = FourierGrid(ntuple(_ -> 10, D), ntuple(_ -> 2.0, D))
        ps = ParticleSet{D,Float64}(300)
        load_uniform!(ps, MersenneTwister(7), ntuple(_ -> 0.0, D), g.L)
        ps.weight .= 0.5 .+ rand(MersenneTwister(8), 300)        # nonuniform weights
        nfield = zeros(g.n)
        density!(nfield, ps, g, shape)
        @test sum(nfield) * prod(g.dx) ≈ sum(ps.weight)
    end
end

@testset "DEP-003 linear field gather (CIC exact)" begin
    for D = 1:3
        g = FourierGrid(ntuple(_ -> 16, D), ntuple(_ -> 1.0, D))
        a, b = 0.5, 1.3
        field = [a + sum(b * (I[d] - 1) * g.dx[d] for d = 1:D) for I in CartesianIndices(g.n)]
        M = 50
        ps = ParticleSet{D,Float64}(M)
        rng = MersenneTwister(3)
        for d = 1:D, p = 1:M
            ps.x[d][p] = (3 + 10 * rand(rng)) * g.dx[d]        # interior: no seam wrap
        end
        out = zeros(M)
        gather_scalar!(out, field, ps, g, CIC())
        exact = [a + sum(b * ps.x[d][p] for d = 1:D) for p = 1:M]
        @test maximum(abs.(out .- exact)) < 1e-12
    end
end

@testset "DEP-004 translation invariance" begin
    g = FourierGrid((32,), (1.0,))
    for shape in (NGP(), CIC(), TSC())
        ps = ParticleSet{1,Float64}(500)
        load_uniform!(ps, MersenneTwister(5), (0.0,), g.L)
        n1, n2 = zeros(g.n), zeros(g.n)
        density!(n1, ps, g, shape)
        ps.x[1] .= mod.(ps.x[1] .+ g.dx[1], g.L[1])          # shift by exactly one cell
        density!(n2, ps, g, shape)
        @test maximum(abs.(n2 .- circshift(n1, 1))) < 1e-12
    end
end

@testset "DEP-005 noise scaling N^(-1/2)" begin
    ncell = 64
    g = FourierGrid((ncell,), (1.0,))
    nppcs = [16, 64, 256, 1024]
    seeds = 1:8
    rms = map(nppcs) do nppc
        acc = 0.0
        for sd in seeds
            ps = ParticleSet{1,Float64}(nppc * ncell)
            load_uniform!(ps, MersenneTwister(sd * 1000 + nppc), (0.0,), g.L)
            nf = zeros(ncell)
            density!(nf, ps, g, CIC())
            acc += std(nf) / mean(nf)
        end
        acc / length(seeds)
    end
    slope = (log(rms[end]) - log(rms[1])) / (log(nppcs[end]) - log(nppcs[1]))
    @test -0.6 < slope < -0.4
end

@testset "deposit/gather adjoint consistency" begin
    for D = 1:3, shape in (NGP(), CIC(), TSC())
        g = FourierGrid(ntuple(_ -> 8, D), ntuple(_ -> 1.0, D))
        ps = ParticleSet{D,Float64}(100)
        load_uniform!(ps, MersenneTwister(11), ntuple(_ -> 0.0, D), g.L)
        vals = randn(MersenneTwister(12), 100)
        field = randn(MersenneTwister(13), g.n...)
        dep = deposit_scalar!(zeros(g.n), ps, vals, g, shape)
        gat = gather_scalar!(zeros(100), field, ps, g, shape)
        @test dot(vec(dep), vec(field)) ≈ dot(vals, gat)       # ⟨deposit·field⟩ = ⟨vals·gather⟩
    end
end

# Cardinal B-spline of the given order from truncated powers, in exact arithmetic.
function exact_spline(order, t::Rational{BigInt})
    total = sum(0:order) do k
        (-1)^k * binomial(order, k) * max(0 // 1, t + order // 2 - k)^(order - 1)
    end
    return total // factorial(order - 1)
end

# Every marker shares its position with one of opposite weight and a small remainder.
# A cell sums K stencil terms, and each spline weight adds a few units of roundoff per
# axis, so its error is at most eps * (K + 8D) * sum(|w|) over the K markers it meets.
@testset "weighted cancellation per cell in $(D)D $T" for D = 1:3, T in (Float32, Float64)
    n, span, groups = 8, T === Float32 ? 4 : 20, 24
    g = FourierGrid(ntuple(_ -> n, D), ntuple(_ -> T(2), D))
    rng = MersenneTwister(97 + D)
    ps = ParticleSet{D,T}(3 * groups)
    size_of_weight() = T(exp2(span * (2 * rand(rng) - 1)))
    values = T[]
    for p = 1:groups
        foreach(x -> x[(3p-2):3p] .= 2 * rand(rng, T), ps.x)
        w = rand(rng, (-1, 1)) * size_of_weight()
        append!(values, (w, size_of_weight(), -w))
    end
    for (order, shape) in enumerate((NGP(), CIC(), TSC(), PCS()))
        exact, scale = zeros(Rational{BigInt}, g.n), zeros(Rational{BigInt}, g.n)
        terms = zeros(Int, g.n)
        # The cell size is a power of two, so the scaled position is exact. The
        # stencil is narrower than the axis, so only the nearest image counts.
        axis_weights = map(ps.x) do x
            map(Iterators.product(1:n, x)) do (i, position)
                t = Rational{BigInt}(position) * n // 2 - (i - 1)
                t -= n * round(BigInt, t // n)
                order == 1 ? Rational{BigInt}(abs(t) < 1 // 2) : exact_spline(order, t)
            end
        end
        for p in eachindex(values), I in CartesianIndices(exact)
            weight = prod(d -> axis_weights[d][I[d], p], 1:D)
            iszero(weight) && continue
            value = Rational{BigInt}(values[p])
            exact[I] += value * weight
            scale[I] += abs(value)
            terms[I] += 1
        end
        bound = @. Rational{BigInt}(eps(T)) * (terms + 8 * D) * scale
        # A lost marker would exceed the bound.
        @test maximum(bound) < minimum(abs, values)
        for deposit! in (deposit_scalar!, deposit_scalar_threaded!)
            out = deposit!(zeros(T, g.n), ps, values, g, shape)
            @test all(abs.(Rational{BigInt}.(out) .- exact) .<= bound)
        end
    end
end

@testset "deposit/gather defensive shape checks" begin
    g = FourierGrid((4, 4), (1.0, 1.0))
    ps = ParticleSet{2,Float64}(1)
    ps.x[1][1], ps.x[2][1] = 0.2, 0.3
    @test_throws DimensionMismatch deposit_scalar!(zeros(3, 4), ps, ones(1), g, CIC())
    @test_throws DimensionMismatch gather_scalar!(zeros(1), zeros(3, 4), ps, g, CIC())
end

@testset "deposit/gather reject non-finite particle positions" begin
    T = Float64
    g = FourierGrid((4,), (1.0,))
    vals = T[1.0]
    field = ones(T, g.n)
    for shape in (NGP(), CIC(), TSC())
        ps = ParticleSet{1,T}(1)
        ps.x[1][1] = T(NaN)
        @test_throws ArgumentError deposit_scalar!(zeros(T, g.n), ps, vals, g, shape)
        @test_throws ArgumentError gather_scalar!(zeros(T, 1), field, ps, g, shape)

        ps.x[1][1] = T(Inf)
        @test_throws ArgumentError density!(zeros(T, g.n), ps, g, shape)
        @test_throws ArgumentError momentum!(ntuple(_ -> zeros(T, g.n), 3), ps, g, shape)
        @test_throws ArgumentError current!(ntuple(_ -> zeros(T, g.n), 3), ps, g, shape)
        @test_throws ArgumentError pressure_tensor!(ntuple(_ -> zeros(T, g.n), 6), ps, g, shape)

        # A late non-finite particle is rejected before any output is written.
        ps2 = ParticleSet{1,T}(2)
        ps2.x[1] .= T[0.1, Inf]
        dep, gout = fill(T(9), g.n), fill(T(9), 2)
        @test_throws ArgumentError deposit_scalar!(dep, ps2, T[2.0, 3.0], g, shape)
        @test_throws ArgumentError gather_scalar!(gout, field, ps2, g, shape)
        @test dep == fill(T(9), g.n) && gout == fill(T(9), 2)
    end
end

@testset "periodic deposit/gather wrap huge finite positions before integer stencils" begin
    g = FourierGrid((4,), (1.0,))
    ps = ParticleSet{1,Float64}(1)
    ps.x[1][1] = 1e100
    for shape in (NGP(), CIC(), TSC())
        @test sum(deposit_scalar!(zeros(g.n), ps, [1.0], g, shape)) ≈ 1.0
        @test isfinite(gather_scalar!(zeros(1), zeros(g.n), ps, g, shape)[1])
    end
end

@testset "deposit/gather AbstractVector indices are decoupled from particle indices" begin
    g = FourierGrid((8,), (1.0,))
    ps = ParticleSet{1,Float64}(3)
    ps.x[1] .= [0.10, 0.35, 0.90]
    vals = [1.0, 2.0, 3.0]
    dep_plain = deposit_scalar!(zeros(g.n), ps, vals, g, CIC())
    @test deposit_scalar!(zeros(g.n), ps, OffsetTestVector(vals, -2), g, CIC()) ≈ dep_plain

    field = randn(MersenneTwister(42), g.n...)
    out_plain = gather_scalar!(zeros(3), field, ps, g, CIC())
    out_data = fill(NaN, 3)
    gather_scalar!(OffsetTestVector(out_data, 5), field, ps, g, CIC())
    @test out_data ≈ out_plain
end

@testset "deposit/gather allocate nothing in steady state" begin
    T = Float64
    g = FourierGrid((16, 16), (1.0, 1.0))
    ps = ParticleSet{2,T}(100)
    load_uniform!(ps, MersenneTwister(21), (0.0, 0.0), (1.0, 1.0))
    vals = copy(ps.weight)
    field = randn(MersenneTwister(22), g.n...)
    dep = zeros(T, g.n)
    out = zeros(T, nparticles(ps))
    deposit_scalar!(dep, ps, vals, g, CIC())
    gather_scalar!(out, field, ps, g, CIC())
    @test (@allocated deposit_scalar!(dep, ps, vals, g, CIC())) == 0
    @test (@allocated gather_scalar!(out, field, ps, g, CIC())) == 0
end

@testset "vector gather shares scalar semantics across shapes and dimensions" begin
    # Both precisions keep the zero-allocation guard.
    for T in (Float32, Float64), D = 1:3, shape in (NGP(), CIC(), TSC())
        g = FourierGrid(ntuple(_ -> 8, D), ntuple(_ -> T(2), D))
        ps = ParticleSet{D,T}(19)
        load_uniform!(ps, MersenneTwister(83), ntuple(_ -> zero(T), D), g.L)
        for d = 1:D
            # Include seams, half-cell ties, out-of-box positions and large wraps.
            ps.x[d][1:6] .= T[0, g.L[d], -g.dx[d]/2, g.dx[d]/2, -3, 1e20]
        end
        fields = ntuple(c -> randn(MersenneTwister(c), T, g.n), 3)
        expected = ntuple(_ -> zeros(T, nparticles(ps)), 3)
        for c = 1:3
            gather_scalar!(expected[c], fields[c], ps, g, shape)
        end
        actual = ntuple(_ -> zeros(T, nparticles(ps)), 3)
        @test gather_vector!(actual, fields, ps, g, shape) === actual
        @test actual == expected
        # Each output may have a different offset; indices are not particle IDs.
        offsets = ntuple(c -> OffsetTestVector(zeros(T, nparticles(ps)), 2c - 5), 3)
        gather_vector!(offsets, fields, ps, g, shape)
        @test ntuple(c -> offsets[c].data, 3) == expected
        gather_vector!(actual, fields, ps, g, shape)
        @test (@allocated gather_vector!(actual, fields, ps, g, shape)) == 0

        empty_ps = ParticleSet{D,T}(0)
        empty_out = ntuple(_ -> T[], 3)
        @test gather_vector!(empty_out, fields, empty_ps, g, shape) === empty_out
    end
end

@testset "vector gather validates all components before output mutation" begin
    g = FourierGrid((8,), (1.0,))
    ps = ParticleSet{1,Float64}(2)
    ps.x[1] .= [0.2, 0.5]
    fields = ntuple(c -> fill(Float64(c), g.n), 3)
    out = ntuple(_ -> fill(9.0, 2), 3)
    for c = 1:3
        bad_fields = ntuple(i -> i == c ? zeros(7) : fields[i], 3)
        @test_throws DimensionMismatch gather_vector!(out, bad_fields, ps, g, CIC())
        @test all(a -> a == fill(9.0, 2), out)
        bad_out = ntuple(i -> i == c ? fill(9.0, 3) : out[i], 3)
        @test_throws DimensionMismatch gather_vector!(bad_out, fields, ps, g, CIC())
        @test all(a -> all(==(9.0), a), bad_out)
    end
    ps.x[1][2] = NaN
    @test_throws ArgumentError gather_vector!(out, fields, ps, g, CIC())
    @test all(a -> a == fill(9.0, 2), out)
end
