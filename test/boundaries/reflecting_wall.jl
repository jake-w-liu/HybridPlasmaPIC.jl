# Specular reflection at the walls of a half-open box.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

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
