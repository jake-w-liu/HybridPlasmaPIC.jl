# Initial positions, velocities and weights of a population.
using HybridPlasmaPIC, Random, Statistics, Test, Main.TestSupport

const N = 4097
# A sample average lies within five standard errors of the exact one.
near(sample, average, spread) = abs(mean(sample) - average) <= 5spread / sqrt(length(sample))

# Always returns the largest uniform number.
struct Largest <: AbstractRNG end
Random.rand(::Largest, ::Type{T}) where {T<:AbstractFloat} = prevfloat(one(T))

@testset "A uniform load fills the half-open box evenly" begin
    for T in (Float32, Float64)
        ps = ParticleSet{2,T}(N)
        @test load_uniform!(ps, Xoshiro(1), (-1, 3), (2, 4)) === ps
        for (x, lo, hi) in zip(ps.x, (-1, 3), (2, 4))
            @test all(y -> lo <= y < hi, x)
            # The largest distance between the sampled and the exact distribution function
            # exceeds 3/sqrt(N) with a probability of 2*exp(-18).
            shares = (sort(x) .- lo) ./ (hi - lo)
            @test maximum(abs, shares .- (1:N) ./ N) <= 3 / sqrt(N)
        end
        # The upper end belongs to the neighboring box, also after rounding.
        load_uniform!(ps, Largest(), (0, 1), (1, 2))
        @test all(<(1), ps.x[1]) && all(<(2), ps.x[2])
    end
end

@testset "A lattice puts one particle into the center of each cell" begin
    for T in (Float32, Float64)
        ps = ParticleSet{2,T}(6)
        # The cells of the box [-1, 3) x [0, 6) measure 2 x 2, and the first axis runs fastest.
        @test load_lattice!(ps, (-1, 0), (3, 6), (2, 3)) === ps
        @test ps.x == ([0, 2, 0, 2, 0, 2], [1, 1, 3, 3, 5, 5])
        line = ParticleSet{1,T}(4)
        @test load_lattice_1d!(line, 2, 4) === line
        @test line.x == ([2.25, 2.75, 3.25, 3.75],)
        # Three equal particles that hold the density 2 in the volume 3*5.
        grid = FourierGrid((4, 4), (T(3), T(5)))
        few = ParticleSet{2,T}(3)
        @test set_density_weight!(few, 2, grid) === few
        @test few.weight == [10, 10, 10]
    end
end

@testset "The load fits even if an intermediate overflows in $T" for T in (Float32, Float64)
    ps = ParticleSet{1,T}(4)
    M = floatmax(T)
    Q = Rational{BigInt}
    for l in (zero(T), -M)
        load_lattice_1d!(ps, l, M)
        @test ps.x[1] == [T(Q(l) + (Q(M) - Q(l)) * (2i - 1) / 8) for i = 1:4]
    end
    # Rounding a cell center to the upper edge must not cross the boundary.
    load_lattice_1d!(ps, one(T), nextfloat(one(T)))
    @test all(isone, ps.x[1])
    rng, reference = Xoshiro(41), Xoshiro(41)
    load_uniform!(ps, rng, (-M,), (M,))
    draws = [rand(reference, T) for _ = 1:4]
    @test all(x -> -M <= x < M, ps.x[1])
    @test ps.x[1] ./ M ≈ 2 .* draws .- 1 atol = 4eps(T)
    @test rand(rng) == rand(reference)
    grid = FourierGrid((2,), (T(2),))
    set_density_weight!(ps, M, grid)
    @test all(==(M / 2), ps.weight)
    before = copy(ps.weight)
    @test_throws ArgumentError set_density_weight!(ps, M, FourierGrid((2,), (T(8),)))
    @test_throws ArgumentError set_density_weight!(ps, nextfloat(zero(T)), grid)
    @test_throws "rounds to zero" set_density_weight!(ps, 1 // big(2)^1100, grid)
    @test ps.weight == before
    @test all(iszero, set_density_weight!(ps, zero(T), grid).weight)
end

@testset "Ordinary loads do not require scratch storage" begin
    ps = ParticleSet{3,Float64}(8)
    rng = Xoshiro(2)
    lo, hi, counts = (0, 0, 0), (1, 1, 1), (2, 2, 2)
    grid = FourierGrid(counts, Float64.(hi))
    @test allocations(load_lattice!, ps, lo, hi, counts) == 0
    @test allocations(load_uniform!, ps, rng, lo, hi) == 0
    @test allocations(load_maxwellian!, ps, rng, lo, hi) == 0
    @test allocations(load_quiet_velocities!, ps, rng, lo, hi) == 0
    @test allocations(set_density_weight!, ps, 1, grid) == 0
end

@testset "A bad destination leaves particle storage and random draws untouched" begin
    ps = ParticleSet{2,Float64}(4)
    foreach(x -> fill!(x, 2), ps.x)
    resize!(ps.x[2], 3)
    v = ParticleSet{1,Float64}(4)
    fill!(v.x[1], 0)
    resize!(v.v[3], 3)
    shared = ParticleSet{1,Float64}(4)
    shared.x = (shared.weight,)
    shared.v = (shared.v[1], shared.v[2], shared.v[2])
    rng = Xoshiro(32)
    u, s = (1, 2, 3), (1, 1, 1)
    grid = FourierGrid((2,), (2.0,))
    before = contents(ps, v, shared)
    check_inputs(
        "one-based axes" => () -> load_lattice!(ps, (0, 0), (1, 1), (2, 2)),
        "one-based axes" => () -> load_uniform!(ps, rng, (0, 0), (1, 1)),
        "one-based axes" => () -> load_maxwellian!(v, rng, u, s),
        "one-based axes" => () -> load_quiet_velocities!(v, rng, u, s),
        "must not alias" => () -> load_lattice_1d!(shared, 0, 1),
        "must not alias" => () -> load_uniform!(shared, rng, (0,), (1,)),
        "must not alias" => () -> set_density_weight!(shared, 4, grid),
        "must not alias" => () -> load_maxwellian!(shared, rng, u, s),
        "must not alias" => () -> load_quiet_velocities!(shared, rng, u, s),
    )
    @test isempty(differences(before, contents(ps, v, shared)))
    @test rand(rng) == rand(Xoshiro(32))
end

@testset "A Maxwellian has the requested drift and spread along each axis" begin
    drift, spread = (3.0, -2.0, 0.5), (1.0, 0.25, 0.0)
    for T in (Float32, Float64)
        # The velocities fill the first N elements of longer arrays.
        longer, x = ntuple(_ -> zeros(T, N + 2), 3), (zeros(T, N),)
        v = map(a -> view(a, 1:N), longer)
        ps = ParticleSet{1,T}(x, v, ones(T, N), UInt64.(1:N), zeros(UInt32, N), 1, 1)
        @test load_maxwellian!(ps, Xoshiro(2), drift, spread) === ps
        for (v, u, s) in zip(ps.v, drift, spread)
            @test near(v, u, s) && near((v .- u) .^ 2, s^2, sqrt(2) * s^2)
        end
        # Neighbors move with opposite thermal velocities, and an odd one moves with the drift.
        @test load_quiet_velocities!(ps, Xoshiro(3), drift, spread) === ps
        for (v, u, s) in zip(ps.v, drift, spread)
            first_half, second_half = v[1:2:(N-1)], v[2:2:N]
            @test maximum(abs, first_half .+ second_half .- 2u) <= 8eps(T)
            @test near((first_half .- u) .^ 2, s^2, sqrt(2) * s^2) && v[N] == u
        end
        @test all(a -> iszero(a[(N+1):end]), longer)
    end
end

@testset "Loaders reject invalid boxes, counts and moments" begin
    ps, rng = ParticleSet{2,Float64}(6), Xoshiro(4)
    grid = FourierGrid((4, 4), (3.0, 5.0))
    lattice(counts) = load_lattice!(ps, (0, 0), (1, 1), counts)
    zeros3 = (0.0, 0.0, 0.0)
    check_inputs(
        "lo[2] must be finite" => () -> load_uniform!(ps, rng, (0.0, NaN), (1, 1)),
        "hi[1] must be finite" => () -> load_uniform!(ps, rng, (0, 0), (Inf, 1.0)),
        "hi[2] must be greater than lo[2]" => () -> load_uniform!(ps, rng, (0, 1), (1, 1)),
        "counts[2] must be positive" => () -> lattice((6, 0)),
        "prod(counts) must fit in Int" => () -> lattice((typemax(Int), 2)),
        "N must equal prod(counts)" => () -> lattice((2, 2)),
        "no particles" => () -> set_density_weight!(ParticleSet{2,Float64}(0), 1, grid),
        "n0 must be finite and non-negative" => () -> set_density_weight!(ps, -1, grid),
        "u0[2] must be finite" => () -> load_maxwellian!(ps, rng, (0.0, Inf, 0.0), zeros3),
        "vth[3] must be finite and non-negative" =>
            () -> load_quiet_velocities!(ps, rng, zeros3, (0.0, 0.0, -1.0)),
    )
end
