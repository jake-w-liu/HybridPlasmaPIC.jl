# The momentum of relativistic particles. The tests of the energy also cover this arithmetic.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

function ions(m::T, w, v) where {T}
    ps = ParticleSet{2,T}(length(w); m)
    ps.weight .= w
    foreach(c -> ps.v[c] .= getindex.(v, c), 1:3)
    return ps
end

# For the speed of light 5 the Lorentz factors of the speeds 3 and 4 are 5/4 and 5/3.
@testset "The momentum contains the Lorentz factor, $T" for T in (Float32, Float64)
    velocities, big_factor = [(3, 0, 0), (0, -4, 0), (0, 0, 0)], T === Float32 ? 2^50 : 2.0^600
    for s in (T(1), T(big_factor), 1 / T(big_factor))
        ps = ions(2 / s, [3, 1, 7], [s .* v for v in velocities])
        exact = (2 * 3 * 3 * 5 / 4, T(-2 * 4 * 5 / big(3)), 0)
        @test total_momentum_relativistic(ps, 5s) === T.(exact)
        @test without_subnormals(() -> total_momentum_relativistic(ps, 5s)) === T.(exact)
    end
    @test total_momentum_relativistic(ions(T(2), [0], [(3, 0, 0)]), 5) === (T(0), T(0), T(0))
    @test total_momentum_relativistic(ParticleSet{2,T}[], 5) === (T(0), T(0), T(0))
end

@testset "The momenta of several species are rounded only once" begin
    # Each momentum is too large for a number, but the difference is not.
    a = ions(2.0^600, [2.0^424], [(3, 0, 1)])
    b = ions(2.0^600, [2.0^424 * (1 - 2.0^-20)], [(-3, 0, 1)])
    p = total_momentum_relativistic([a, b], 2.0^40)
    @test p[1] == 3 * 2.0^1004 && p[2] == 0 && p[3] == Inf
end

@testset "Invalid particles are refused" begin
    momentum(; m = 1.0, w = 1, v = 3, c = 5) =
        () -> total_momentum_relativistic(ions(m, [w], [(v, 0, 0)]), c)
    (; x, v, weight, id, tag) = ions(1.0, [1, 1], [(3, 0, 0), (0, 4, 0)])
    scattered = ParticleSet{2,Float64}(x, v, view(weight, [1, 2]), id, tag, 1.0, 1.0)
    check_inputs(
        "c must be finite and positive" => momentum(; c = 0),
        "|v| ≥ c" => momentum(; v = 5),
        "finite masses and weights" => momentum(; w = Inf),
        "finite masses and weights" => momentum(; m = NaN),
        "velocity component 1 must be finite" => momentum(; v = NaN),
        "CPU strided" => () -> total_momentum_relativistic(scattered, 5),
    )
end
