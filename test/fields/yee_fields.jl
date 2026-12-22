# Differences of the Yee fields, conducting walls and the grid with unequal cells.
using HybridPlasmaPIC, Test, Main.TestSupport
include("support/yee.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

divergence(F, g, electric, s, minus = -) =
    reduce(+, slope(F, g, electric, d, s, d, minus) for d in eachindex(s))

@testset "Curl and divergence on $n cells, $T" for T in (Float32, Float64),
    (n, dx, boundaries) in GRIDS

    g = grid(T, n, dx, boundaries)
    # Differences of the largest numbers overflow, although their quotients can be finite.
    for size in (T(1), floatmax(T))
        fields = fill_fields!(YeeFields(g), size, size, g)
        for (field, F, out) in ((:electric, fields.E, fields.B), (:magnetic, fields.B, fields.E))
            electric = field === :electric
            result = map(similar, out)
            @test yee_curl!(result, F, g; field) === result
            @test agree(result, curl(F, g, electric), curl(sizes(F), g, electric, +))

            inner = electric ? n .- (!).(g.periodic) : n
            flux = zeros(T, inner)
            @test yee_divergence!(flux, F, g; field) === flux
            for I in CartesianIndices(flux)
                # The sum of the electric fluxes is not taken on the walls.
                s = electric ? 2 .* Tuple(I) .- 2 .* g.periodic : 2 .* Tuple(I) .- 1
                exact = divergence(F, g, electric, s)
                @test agrees(flux[I], exact, divergence(sizes(F), g, electric, s, +))
            end
        end
    end
end

@testset "Charge on the nodes" begin
    E1 = [0.5, -0.25, 1.0]
    for (boundaries, charge) in
        ((:pec,) => [0.5, -0.75, 1.25, -1.0], (:periodic,) => [-0.5, -0.75, 1.25])
        g = grid(Float64, (3,), (0.75,), boundaries)
        E = YeeFields(g).E
        E[1] .= E1
        out = zero(charge)
        @test yee_electric_charge!(out, E, g) === out == charge
    end
end

@testset "Conducting walls carry no tangential E and no normal B" begin
    for (n, dx, boundaries) in GRIDS
        g = grid(Float64, n, dx, boundaries)
        fields = YeeFields(g)
        for a in (fields.E..., fields.B...)
            fill!(a, 1)
        end
        apply_yee_pec!(fields, g)
        for (electric, F) in ((true, fields.E), (false, fields.B)), c = 1:3
            on_wall(s) = any(
                d -> nodal(electric, c, d) && !g.periodic[d] && s[d] in (0, 2n[d]),
                eachindex(n),
            )
            @test F[c] == map(I -> !on_wall(place(electric, c, I)), CartesianIndices(F[c]))
        end
    end
end

@testset "A grid with unequal cells" begin
    nodes = Float32[-0.0, 0.5, 2, 2.75]
    g = NonuniformYeeGrid(nodes)
    @test (g.n, g.L, g.periodic) == ((3,), (2.75f0,), (false,))
    nodes[2] = 1
    centers = Float32[0.25, 1.25, 2.375]
    for (field, places) in (:electric => (centers, 0, 0), :magnetic => (0, centers, centers))
        for c = 1:3
            expected = places[c] == 0 ? Float32[0, 0.5, 2, 2.75] : centers
            @test yee_coordinates(g, field, c) == (expected,)
        end
    end
    fields = YeeFields(g)
    @test map(length, fields.E) == (3, 4, 4) && map(length, fields.B) == (4, 3, 3)
    foreach(a -> fill!(a, 1), (fields.E..., fields.B...))
    @test apply_yee_pec!(fields, g) === fields
    walls = [0, 1, 1, 0]
    @test fields.E == (ones(3), walls, walls) && fields.B == (walls, ones(3), ones(3))
end

@testset "Invalid fields are refused" begin
    g = grid(Float64, (3,), (1,), (:periodic,))
    wall = grid(Float64, (3,), (1,), (:pec,))
    E, B, out = YeeFields(g).E, YeeFields(g).B, zeros(3)
    broken = ([NaN, 0, 0], E[2], E[3])
    tangential = YeeFields(wall).E
    tangential[3][4] = 1
    shared = YeeFields((E[1], E[1], E[3]), B)
    unequal = NonuniformYeeGrid([0, 0.5, 2])
    fields = YeeFields(unequal)
    repeated = YeeFields((fields.E[1], fields.E[2], fields.E[2]), fields.B)
    check_inputs(
        "a Yee vector has three components" => () -> yee_curl!(B, E[1:2], g),
        "require CPU strided arrays" => () -> yee_curl!(B, map(a -> Float32.(a), E), g),
        "Yee component 2 has the wrong shape" => () -> yee_curl!(B, (E[1], zeros(4), E[3]), g),
        "input and output must not alias" => () -> yee_curl!(E, E, g),
        "Yee curl outputs must not alias" => () -> yee_curl!((B[1], B[2], B[1]), E, g),
        "Yee curl input must be finite" => () -> yee_curl!(B, broken, g),
        "must match the grid precision" => () -> yee_divergence!(zeros(Float32, 3), B, g),
        "output has the wrong shape" => () -> yee_divergence!(zeros(4), B, g),
        "divergence input and output must not alias" => () -> yee_divergence!(B[1], B, g),
        "divergence input must be finite" =>
            () -> yee_divergence!(out, broken, g; field = :electric),
        "Yee electric data must be finite" => () -> yee_electric_charge!(out, broken, g),
        "zero tangential electric data" => () -> yee_electric_charge!(zeros(4), tangential, wall),
        "charge output must match" => () -> yee_electric_charge!(zeros(Float32, 3), E, g),
        "charge output has the wrong shape" => () -> yee_electric_charge!(zeros(4), E, g),
        "charge input and output must not alias" => () -> yee_electric_charge!(E[1], E, g),
        "arrays must not alias" => () -> apply_yee_pec!(shared, g),
        "at least three finite nodes" => () -> NonuniformYeeGrid([0.0, 1.0]),
        "at least three finite nodes" => () -> NonuniformYeeGrid([0.5, 1.0, 2.0]),
        "at least three finite nodes" => () -> NonuniformYeeGrid([0.0, 1.0, Inf]),
        "nodes must strictly increase" => () -> NonuniformYeeGrid([0.0, 1.0, 1.0]),
        "component must be 1, 2, or 3" => () -> yee_coordinates(unequal, :electric, 4),
        "component 1 has the wrong shape" => () -> apply_yee_pec!(YeeFields(g), unequal),
        "arrays must not alias" => () -> apply_yee_pec!(repeated, unequal),
    )
end
