# Threaded deposition (§21.4). Oracle: deposit_scalar_threaded! reproduces the
# serial deposit_scalar! for every D∈{1,2,3} and every shape, to within an
# rtol tolerating only floating-point reduction-order differences; conservation
# (Σ out = Σ vals) is preserved; density_threaded! matches density!. With
# nthreads() > 1 the same comparisons exercise the partial-accumulator reduction.

using HybridPlasmaPIC, Test, LinearAlgebra, Random

@info "test_threaded: Threads.nthreads() = $(Threads.nthreads())"

struct ThreadOffsetVector{T,V<:AbstractVector{T}} <: AbstractVector{T}
    data::V
    first_index::Int
end

Base.size(v::ThreadOffsetVector) = size(v.data)
Base.axes(v::ThreadOffsetVector) = (v.first_index:(v.first_index+length(v.data)-1),)
Base.IndexStyle(::Type{<:ThreadOffsetVector}) = IndexLinear()
Base.getindex(v::ThreadOffsetVector, i::Int) = v.data[i-v.first_index+1]
Base.setindex!(v::ThreadOffsetVector, x, i::Int) = (v.data[i-v.first_index+1] = x)

@testset "THR-001 threaded == serial deposit_scalar! and density!" begin
    T = Float64
    for D = 1:3, shape in (NGP(), CIC(), TSC())
        n = ntuple(_ -> 9, D)
        g = FourierGrid(n, ntuple(_ -> 1.7, D))
        N = 3333   # not divisible by typical nthreads → exercises ranged partition
        ps = ParticleSet{D,T}(N)
        load_uniform!(ps, MersenneTwister(100 + D), ntuple(_ -> 0.0, D), ntuple(d -> g.L[d], D))
        ps.weight .= 0.5 .+ rand(MersenneTwister(101 + D), N)
        vals = randn(MersenneTwister(200 + D), N)

        serial = zeros(T, n)
        deposit_scalar!(serial, ps, vals, g, shape)
        thr = Array{T,D}(undef, n)                  # output is overwritten, not accumulated
        deposit_scalar_threaded!(thr, ps, vals, g, shape)
        @test isapprox(thr, serial; rtol = 1e-10, atol = 1e-12)
        @test maximum(abs.(thr .- serial)) < 1e-10 * (maximum(abs.(serial)) + 1)
        @test sum(thr) ≈ sum(vals)                  # partition of unity

        # Offset-indexed values are read by position, not by index value.
        offset = zeros(T, n)
        deposit_scalar_threaded!(offset, ps, ThreadOffsetVector(vals, -5), g, shape)
        @test offset ≈ serial

        nser = Array{T,D}(undef, n)
        density!(nser, ps, g, shape)
        nthr = Array{T,D}(undef, n)
        density_threaded!(nthr, ps, g, shape)
        @test isapprox(nthr, nser; rtol = 1e-10, atol = 1e-12)
        @test sum(nthr) * prod(g.dx) ≈ sum(ps.weight)
    end
end

@testset "THR-004 edge cases (N=0, single particle)" begin
    T = Float64
    g = FourierGrid((8, 8), (1.0, 1.0))
    z = ones(T, g.n)
    deposit_scalar_threaded!(z, ParticleSet{2,T}(0), T[], g, CIC())
    @test all(==(zero(T)), z)
    # One particle: fewer particles than threads leaves empty partitions.
    ps1 = ParticleSet{2,T}(1)
    ps1.x[1][1] = 3.2
    ps1.x[2][1] = 5.1
    s = zeros(T, g.n)
    deposit_scalar!(s, ps1, T[2.5], g, CIC())
    t = zeros(T, g.n)
    deposit_scalar_threaded!(t, ps1, T[2.5], g, CIC())
    @test isapprox(t, s; rtol = 1e-12, atol = 1e-14)
    @test sum(t) ≈ 2.5
end

@testset "THR-005 length, size and non-finite position guards" begin
    T = Float64
    g = FourierGrid((6,), (1.0,))
    ps = ParticleSet{1,T}(10)
    @test_throws DimensionMismatch deposit_scalar_threaded!(zeros(T, 6), ps, zeros(T, 9), g, CIC())
    @test_throws DimensionMismatch deposit_scalar_threaded!(zeros(T, 5), ps, zeros(T, 10), g, CIC())
    @test_throws DimensionMismatch density_threaded!(zeros(T, 5), ps, g, CIC())
    ps = ParticleSet{1,T}(1)
    ps.x[1][1] = T(Inf)
    @test_throws ArgumentError deposit_scalar_threaded!(zeros(T, g.n), ps, T[1.0], g, CIC())
    @test_throws ArgumentError density_threaded!(zeros(T, g.n), ps, g, CIC())
end

@testset "THR-007 deposition rejects storage overlap before mutation" begin
    # The overlap check is generic in T and shape; D=1 and D=3 cover reshaped outputs.
    T = Float64
    shape = CIC()
    for D in (1, 3)
        g = FourierGrid(ntuple(_ -> 2, D), ntuple(_ -> one(T), D))
        count = prod(g.n)
        for operation in (deposit_scalar!, deposit_scalar_threaded!, density!, density_threaded!),
            alias in (:values, :view, :weight, :position, :velocity)

            isdensity = operation === density! || operation === density_threaded!
            isdensity && alias in (:values, :view) && continue
            ps = ParticleSet{D,T}(count)
            for d = 1:D
                ps.x[d] .= T(0.2d)
            end
            for c = 1:3
                ps.v[c] .= T(c)
            end
            ps.weight .= T.(1:count)
            vals = T.(2:count+1)
            out = fill(T(7), g.n)
            if alias === :values
                vals = vec(out)
            elseif alias === :view
                vals = view(vec(out), :)
            elseif alias === :weight
                out = reshape(ps.weight, g.n)
            elseif alias === :position
                out = reshape(ps.x[D], g.n)
            else
                out = reshape(ps.v[3], g.n)
            end
            arrays = (out, vals, ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
            before = map(copy, arrays)
            if isdensity
                @test_throws ArgumentError operation(out, ps, g, shape)
            else
                @test_throws ArgumentError operation(out, ps, vals, g, shape)
            end
            @test all(isequal(a, b) for (a, b) in zip(arrays, before))
        end
        # Empty value views still share backing storage with the output.
        for operation in (deposit_scalar!, deposit_scalar_threaded!)
            out = fill(T(7), g.n)
            vals = view(vec(out), 1:0)
            @test_throws ArgumentError operation(out, ParticleSet{D,T}(0), vals, g, shape)
            @test all(==(T(7)), out)
        end
    end
end
