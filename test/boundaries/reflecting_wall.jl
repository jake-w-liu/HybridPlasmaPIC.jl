# Specular reflection at the walls of a half-open box.
using HybridPlasmaPIC, Test, Main.TestSupport

@testset "A wall mirrors the position and turns the normal velocity" begin
    for T in (Float32, Float64)
        ps = ParticleSet{2,T}(5)
        # In the box [-1, 3) x [0, 8) the lower wall is inside and the upper wall is not.
        ps.x[1] .= (-1.5, -1, 1, 3, 4)
        ps.x[2] .= (4, -2, 8.5, 0, 7)
        for c = 1:3
            ps.v[c] .= c
        end
        @test apply_reflecting!(ps, (-1, 0), (3, 8)) === ps
        @test ps.x == ([-0.5, -1, 1, prevfloat(T(3)), 2], [4, 2, 7.5, 0, 7])
        @test ps.v == ([-1, 1, 1, -1, -1], [2, -2, -2, 2, 2], [3, 3, 3, 3, 3])
    end
    ps = ParticleSet{2,Float64}(1)
    ps.x[1] .= 1.5
    ps.x[2] .= Inf
    ps.v[1] .= 1
    check_inputs(
        "x[2][1] must be finite" => () -> apply_reflecting!(ps, (0, 0), (1, 1)),
        "hi[2] must be greater than lo[2]" => () -> apply_reflecting!(ps, (0, 1), (1, 1)),
    )
    @test (ps.x[1], ps.v[1]) == ([1.5], [1])
end

@testset "A mirror image fits even when twice the wall does not" for T in (Float32, Float64)
    ps = ParticleSet{1,T}(2)
    M = floatmax(T)
    wall = T(0.75) * M
    reflected = T(2 * Rational{BigInt}(wall) - Rational{BigInt}(M))
    for sign in (one(T), -one(T))
        ps.x[1] .= (sign * M, 0)
        fill!(ps.v[1], one(T))
        lo, hi = sign > 0 ? (-M / 4, wall) : (-wall, M / 4)
        apply_reflecting!(ps, (lo,), (hi,))
        @test ps.x[1] == [sign * reflected, 0]
        @test ps.v[1] == [-1, 1]
        @test allocations(apply_reflecting!, ps, (lo,), (hi,)) == 0
    end
    ps.x[1] .= (-1, -2)
    resize!(ps.v[1], 1)
    before = contents(ps)
    @test_throws "one-based axes" apply_reflecting!(ps, (0,), (3,))
    @test isempty(differences(before, contents(ps)))
    ps.v = (ps.x[1], ps.v[2], ps.v[3])
    @test_throws "must not alias" apply_reflecting!(ps, (0,), (3,))
    @test ps.x[1] == [-1, -2]
end
