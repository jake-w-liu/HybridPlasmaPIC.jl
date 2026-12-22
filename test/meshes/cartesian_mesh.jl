# The staggered Cartesian mesh of the bounded Maxwell solvers.
using HybridPlasmaPIC, Test, Main.TestSupport

@testset "Every component lies on its own edges or faces" begin
    for T in (Float32, Float64)
        # Three conducting cells of width 2 and four periodic cells of width 1/2. A conducting
        # axis keeps both walls, a periodic axis omits its second end.
        grid = YeeGrid((3, 4), (6, T(2)); boundaries = (:pec, :periodic))
        @test grid.n == (3, 4) && grid.dx === (T(2), T(1 / 2)) && grid.periodic == (false, true)
        walls, centers, nodes, middles = 0:2:6, 1:2:5, 0:0.5:1.5, 0.25:0.5:1.75
        # Electric component c lies between the nodes of axis c, magnetic component c between
        # those of all other axes.
        for (field, expected) in (
            :electric => ((centers, nodes), (walls, middles), (walls, nodes)),
            :magnetic => ((walls, middles), (centers, nodes), (centers, middles)),
        )
            for c = 1:3
                coordinates = yee_coordinates(grid, field, c)
                @test coordinates == expected[c] && eltype(coordinates[1]) === T
            end
        end
    end
end

@testset "Invalid grids and components are refused" begin
    grid = YeeGrid((2,), (1.0,))
    check_inputs(
        "D must be 1, 2, or 3" => () -> YeeGrid((2, 2, 2, 2), (1.0, 1.0, 1.0, 1.0)),
        "at least two cells" => () -> YeeGrid((1,), (1.0,)),
        "node counts must fit Int" => () -> YeeGrid((typemax(Int),), (1.0,)),
        "grid lengths must be finite" => () -> YeeGrid((2,), (Inf,)),
        "reciprocals must be finite" => () -> YeeGrid((2,), (nextfloat(0.0),)),
        "one boundary pair" => () -> YeeGrid((2,), (1.0,); boundaries = (:pec, :pec)),
        ":pec or :periodic" => () -> YeeGrid((2,), (1.0,); boundaries = (:open,)),
        "supports Float32 and Float64" => () -> YeeGrid((2,), (big"1.0",)),
        ":electric or :magnetic" => () -> yee_coordinates(grid, :current, 1),
        "component must be 1, 2, or 3" => () -> yee_coordinates(grid, :electric, 4),
    )
end
