using HybridPlasmaPIC, Test

# Derive every image from exact periodic reduction and represented cell width.
@testset "Physical nearest nodes on both sides of periodic midpoints in $T" for T in
                                                                                (Float32, Float64)
    Q = Rational{BigInt}
    for (n, L) in ((8, 8nextfloat(one(T))), (8, T(8)), (7, one(T)), (11, T(0.1)), (13, T(1.5)))
        g = FourierGrid((n,), (L,))
        h = only(g.dx)
        points = T[]
        for j = -2n:2n, turn in (-1, 0, 1)
            mid = T((Q(j) + 1 // 2) * Q(h) + turn * Q(L))
            append!(points, (prevfloat(mid), mid, nextfloat(mid)))
        end
        push!(points, zero(T), -zero(T), L, -L, floatmax(T), -floatmax(T))
        p = ParticleSet{1,T}(length(points))
        p.x[1] .= points
        p.weight .= 1
        p.v[1] .= 1
        node(x) = mod(floor(Int, mod(Q(x), Q(L)) / Q(h) + 1 // 2), n) + 1
        nodes = node.(points)
        field = T.(1:n)
        expected = T.(nodes)
        @test gather_scalar!(similar(expected), field, p, g, NGP()) == expected
        @test all(
            ==(expected),
            gather_vector!(map(similar, p.v), (field, field, field), p, g, NGP()),
        )
        @test [HybridPlasmaPIC._electron_ion_node(p, g, i) for i in eachindex(points)] == nodes
        @test first.(only.(HybridPlasmaPIC._ec_stencil_receipt(p, g, NGP()))) ==
              [mod(x, L) / h for x in points]
        @test [
            mod(only(t).base, n) + 1 for t in HybridPlasmaPIC._ec_stencil_receipt(p, g, NGP())
        ] == nodes
        multiplicity = T[count(==(j), nodes) for j = 1:n]
        for scatter in (deposit_scalar!, deposit_scalar_threaded!)
            @test scatter(similar(field), p, p.weight, g, NGP()) == multiplicity
        end
        density = density!(similar(field), p, g, NGP())
        @test density ≈ multiplicity ./ h rtol = 2eps(T)
        @test first(momentum!(ntuple(_ -> similar(field), 3), p, g, NGP())) == density
    end
end

@testset "Wide periodic NGP axes keep every integer node" begin
    # No FFT workspace is needed for this one-axis stencil decision.
    Q = Rational{BigInt}
    n = 2^24 + 4
    h = 1.5f0
    L = Float32(n) * h
    x = Float32(3 * 2^23 + 2)
    @test x / h == Float32(2^24 + 2)
    @test HybridPlasmaPIC._ngp_periodic_node(x, L, h) == 2^24 + 1
    for j in (2^23 - 2, 2^23, 2^23 + 1, 2^24 - 2, 2^24 + 1),
        dx in (1.5f0, 1.75f0, nextfloat(1.0f0), 2.75f0)

        period = Float32(n) * dx
        mid = Float32((Q(j) + 1 // 2) * Q(dx))
        for a in (prevfloat(mid), mid, nextfloat(mid)), value in (a, -a, a - period)
            exact = floor(Int, mod(Q(value), Q(period)) / Q(dx) + 1 // 2)
            @test HybridPlasmaPIC._ngp_periodic_node(value, period, dx) == exact
        end
    end
end
