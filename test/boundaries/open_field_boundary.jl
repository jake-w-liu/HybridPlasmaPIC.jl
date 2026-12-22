# Loss of particles that leave an open box.
using HybridPlasmaPIC, Test, Main.TestSupport

@testset "Particles outside the half-open box are removed and the others keep their order" begin
    for T in (Float32, Float64)
        ps = ParticleSet{2,T}(7)
        # In the box [1, 2) x [-1, 3) the lower walls are inside and the upper walls are not.
        ps.x[1] .= (1, prevfloat(one(T)), 1.5, prevfloat(T(2)), 2, 1.5, 1.25)
        ps.x[2] .= (-1, 0, 3, prevfloat(T(3)), 0, prevfloat(-one(T)), 0)
        for c = 1:3
            ps.v[c] .= c .* (1:7)
        end
        ps.weight .= 8:14
        ps.tag .= 15:21
        content() = map(copy, (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))
        inside = map(a -> a[[1, 4, 7]], content())
        @test apply_absorbing!(ps, (1, -1), (2, 3)) == 4
        @test content() == inside
        @test apply_absorbing!(ps, (1, -1), (2, 3)) == 0 && content() == inside
        without(d) = (ps.x[d][3] = NaN; apply_absorbing!(ps, (1, -1), (2, 3)))
        check_inputs(
            "hi[2] must be greater than lo[2]" => () -> apply_absorbing!(ps, (1, 3), (2, 3)),
            "x[2][3] must be finite" => () -> without(2),
            "x[1][3] must be finite" => () -> without(1),
        )
        @test content()[3:end] == inside[3:end]
    end
end
