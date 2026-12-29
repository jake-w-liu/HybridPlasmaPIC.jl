using HybridPlasmaPIC, Test

@testset "Small spline tails on the negative periodic image in $T" for T in (Float32, Float64)
    gap = eps(T) / 8
    half = T(-0.5)
    for n in ((5,), (5, 3), (5, 3, 2))
        g = FourierGrid(n, T.(n))
        for (shape, x, node, scale) in (
            (CIC(), -gap, 5, inv(gap)),
            (TSC(), prevfloat(half), 4, T(2) / (half - prevfloat(half))^2),
            (PCS(), -gap, 4, T(6) / gap^3),
        )
            # The exact cardinal weight on the chosen plane is 1/scale.
            row = ParticleSet{length(n),T}(1)
            row.x[1][1] = x
            row.weight[1] = scale
            row.v[1][1] = 1
            field = zeros(T, n)
            selectdim(field, 1, node) .= scale
            sample = gather_scalar!(zeros(T, 1), field, row, g, shape)
            @test only(sample) ≈ one(T) atol = 16eps(T)
            vector = gather_vector!(map(similar, row.v), (field, field, field), row, g, shape)
            @test all(==(sample), vector)
            for scatter in (deposit_scalar!, deposit_scalar_threaded!)
                out = scatter(similar(field), row, row.weight, g, shape)
                @test sum(selectdim(out, 1, node)) ≈ one(T) atol = 16eps(T)
            end
            density = density!(similar(field), row, g, shape)
            @test sum(selectdim(density, 1, node)) ≈ one(T) atol = 16eps(T)
            @test first(momentum!(ntuple(_ -> similar(field), 3), row, g, shape)) == density
        end
    end
    # Signed displacement includes the difference between L and n*dx.
    g = FourierGrid((7,), (one(T),))
    p = ParticleSet{1,T}(1)
    p.x[1][1] = -gap
    Q = Rational{BigInt}
    delta = (1 - Q(gap)) / Q(only(g.dx)) - 7
    field = zeros(T, 7)
    field[delta < 0 ? 7 : 2] = 1
    @test only(gather_scalar!(zeros(T, 1), field, p, g, CIC())) == T(abs(delta))
end
