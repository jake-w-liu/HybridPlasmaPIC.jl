# Vertices, edges and faces of a refined box, and the sums over them.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("../support/adaptive_maxwell.jl")

@testset "The theorems of Stokes and Gauss are exact, periodic = $periodic" for periodic in (
    PEC,
    (true, false, true),
)
    topology = topology_of(; periodic)
    (; vertices, edges, faces) = topology
    @test sum(topology.cell_volumes) == prod(Q.(SIZE))
    potential, circulation = mod.(7 .* eachindex(vertices), 11), mod.(5 .* eachindex(edges), 13)
    @test all(iszero, adaptive_yee_curl(topology, adaptive_yee_gradient(topology, potential)))
    @test all(iszero, adaptive_yee_divergence(topology, adaptive_yee_curl(topology, circulation)))
    any(periodic) && continue
    # The potential 2x - y + 3z, the curl of (-y, x, 0) and the divergence of (x, y, z).
    slope = adaptive_yee_gradient(topology, [2x - y + 3z for (x, y, z) in vertices])
    @test slope == along(topology, (2, -1, 3))
    lengths = along(topology, (1, 1, 1))
    turning = [(-middle(e, 2), middle(e, 1), 0)[e.axis] for e in edges] .* lengths
    @test adaptive_yee_curl(topology, turning) == flux(topology, x -> (0, 0, 2))
    growing = adaptive_yee_divergence(topology, flux(topology, identity))
    @test growing == 3 * topology.cell_volumes
end

@testset "Fields of a uniform grid keep their integrals, $T" for T in (Float32, Float64)
    topology = topology_of(; periodic = (true, false, false), T)
    g = YeeGrid((6, 12, 6), T.(SIZE); boundaries = (:periodic, :pec, :pec))
    fields = YeeFields(g)
    uniform = T.((1 / 2, -3 / 4, 5 / 4))
    # Only the field along a wall is zero there, and so is the magnetic field through it.
    for c = 1:3, I in CartesianIndices(fields.E[c])
        on_wall(d) = I[d] == 1 || I[d] == g.n[d] + 1
        any(d -> d != c && on_wall(d), 2:3) || (fields.E[c][I] = uniform[c])
    end
    fields.B[1] .= uniform[1]
    (; electric, magnetic) = adaptive_yee_restrict(topology, g, fields)
    inside(e) = all(d -> d == e.axis || 0 < e.lower[d] < Q(SIZE[d]), 2:3)
    expected = along(topology, uniform) .* inside.(topology.edges)
    @test electric == expected
    @test magnetic == flux(topology, x -> (uniform[1], 0, 0))

    fields.E[3] .*= rand(T, size(fields.E[3]))
    electric = adaptive_yee_restrict(topology, g, fields).electric
    # The curl of the integrals is the integral of the curl of the grid.
    yee_curl!(fields.B, fields.E, g; field = :electric)
    turned = adaptive_yee_restrict(topology, g, fields).magnetic
    @test maximum(abs, adaptive_yee_curl(topology, electric) - turned) < 64eps(T)
end

@testset "Invalid meshes and fields" begin
    topology = topology_of()
    walls = map(_ -> :pec, SIZE)
    restrict(n, L = SIZE; boundaries = walls) = function ()
        g = YeeGrid(n, L; boundaries)
        return adaptive_yee_restrict(topology, g, YeeFields(g))
    end
    square = CartesianAMRHierarchy((3, 3), (3.0, 3.0))
    insulated = CartesianAMRHierarchy((3, 3, 3), SIZE; neumann = (true, false, false))
    gradient(values) = () -> adaptive_yee_gradient(topology, values)
    count = length(topology.vertices)
    check_inputs(
        "requires a 3D hierarchy" => () -> AdaptiveYeeTopology(square),
        "periodic or PEC field faces" => () -> AdaptiveYeeTopology(insulated),
        "cochain length differs" => gradient(zeros(count + 1)),
        "cochain must be finite" => gradient(fill(Q(1 // big(0)), count)),
        "finite integers, rationals or IEEE floats" => gradient(fill(Inf, count)),
        "finite integers, rationals or IEEE floats" => gradient(zeros(BigFloat, count)),
        "domains or boundary masks differ" => restrict((6, 6, 6), 2 .* SIZE),
        "domains or boundary masks differ" =>
            restrict((6, 6, 6); boundaries = (:periodic, :pec, :pec)),
        "does not resolve the adaptive dyadic lattice" => restrict((6, 6, 3)),
    )
end
