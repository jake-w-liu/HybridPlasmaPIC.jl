# Triangular clouds on the unequal cells of a refined interval.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = H._exact_rational

# Cells of width 2, 1, 1/2 (four times), 1 and 2.
const MESH = StaticAMRHierarchy1D(4, 8.0, ((1, 2, 3), (2, 2, 3)))
const NODES = MESH.vertices

# Mean of f over the cloud. Between the kinks of the cloud and the nodes, the integrand is a
# polynomial of degree two or less, which Milne's rule integrates exactly.
function mean(f, x, a)
    ends = sort!(unique!([x - a; x; x + a; filter(y -> abs(y - x) < a, NODES)]))
    g(y) = (a - abs(y - x)) / a^2 * f(y)
    return sum(zip(ends, ends[2:end])) do (l, u)
        (u - l) / 3 * (2g((3l + u) / 4) - g((l + u) / 2) + 2g((l + 3u) / 4))
    end
end

# Linear function of node i, continued as a constant outside the interval.
function hat(i, y)
    y = clamp(y, 0, 8)
    i > 1 && NODES[i-1] <= y <= NODES[i] && return (y - NODES[i-1]) / (NODES[i] - NODES[i-1])
    i < 9 && NODES[i] <= y <= NODES[i+1] && return (NODES[i+1] - y) / (NODES[i+1] - NODES[i])
    return zero(y)
end

function population(T, x; q = 1, weight = ones(length(x)))
    p = ParticleSet{1,T}(length(x); q)
    p.x[1] .= x
    p.weight .= weight
    return p
end
charges(species, cloud) = H._sce_cloud_charge!(similar(NODES), species, MESH, cloud)
const NARROW = YeeTriangularCloud(0.25)

@testset "A cloud adds its mean of each linear function to the charge of the node" begin
    # The clouds lie at a wall, on a node, inside a cell and over a wall. The last one of each
    # population is a tracer without charge.
    species = (
        population(Float32, [0.125, 3.0, 5.0]; weight = [1, 0.75, 0]),
        population(Float64, [4.3, 7.9, 1.0]; q = -0.3, weight = [0.7, 9, 0]),
    )
    # The widths are smaller than a cell, larger than several cells and larger than the box.
    for cloud in YeeTriangularCloud.((0.25f0, 1.5, 20.0))
        a = Q(cloud.half_width)
        expected = zeros(Rational{BigInt}, 9)
        for p in species, (x, w) in zip(p.x[1], p.weight), i = 1:9
            expected[i] += Q(p.q) * Q(w) * mean(y -> hat(i, y), Q(x), a)
        end
        @test charges(species, cloud) == expected
        # A background fills the volume of each node, and the plates close the total charge.
        right = -sum(expected) - 4 - 2
        source = H._sce_source_rhs!(similar(NODES), species, MESH, cloud, 0.5, 2, right)
        @test source == expected + MESH.dual_volumes / 2 + [2; zeros(Int, 7); right]
        # The force is the mean of a field that is constant in each cell and zero outside.
        E = [1.0, -2.0, 3.0, 5.0, -7.0, 11.0, 13.0, -17.0]
        field(y) = 0 < y < 8 ? E[searchsortedlast(NODES, y)] : 0
        for x in Q.((0.125, 3.0, 4.3, 7.9))
            @test H._sce_cloud_gather(E, x, MESH, cloud) == mean(y -> Q(field(y)), x, a)
        end
    end
end

@testset "The current of a moving cloud takes charge from one node to the next" begin
    heavy(x) = population(Float64, x; q = -0.3, weight = [0.7, 9])
    old = (population(Float32, [0.5, 3.0]), heavy([4.25, 6.0]))
    new = (population(Float32, [3.0, 2.875]), heavy([7.5, 6.0]))
    current = H._sce_cloud_impulse!(similar(MESH.widths), old, new, MESH, NARROW)
    @test charges(new, NARROW) - charges(old, NARROW) == [0; current] - [current; 0]
    # No cloud reaches a wall, so the total current is the change of the dipole moment.
    dipole = Q(3 - 0.5) + Q(2.875 - 3) - Q(0.3) * Q(0.7) * Q(7.5 - 4.25)
    @test sum(MESH.widths .* current) == dipole
end

@testset "Particles are listed by cell and counted at the interfaces that they pass" begin
    species = [population(Float64, [4.0, 0.5, 3.0]), population(Float64, [7.0, 0.25, 3.0])]
    # A node belongs to the cell on its right: 3 starts cell 3 and 4 starts cell 5.
    bins = H._sce_bins(species, MESH)
    @test bins.offsets == [1, 3, 3, 5, 5, 6, 6, 6, 7]
    @test (bins.species, bins.particle) == ([1, 2, 1, 2, 1, 2], [2, 2, 3, 3, 1, 1])
    @test H._sce_validate_bins(bins, species, MESH) === nothing
    # The cell width changes at 2, 3, 5 and 6. In order, the particles pass 5, 2 and 3, 3, then
    # 6, 5 and 3, and nothing for a move inside a cell and one to the right of the node.
    moved = [population(Float64, [5.0, 3.25, 2.5]), population(Float64, [2.5, 0.75, 3.25])]
    @test H._sce_crossings(species, moved, MESH) == [1, 3, 2, 1]
    function damaged(change)
        copied = H._sce_bins(species, MESH)
        change(copied)
        return () -> H._sce_validate_bins(copied, species, MESH)
    end
    check_inputs(
        "no physical support" => () -> H._sce_cloud_gather(ones(8), Q(-1), MESH, NARROW),
        "must have exact zero total" =>
            () -> H._sce_source_rhs!(similar(NODES), species, MESH, NARROW, 0, 0, Q(0)),
        "inconsistent sizes" => damaged(b -> pop!(b.particle)),
        "invalid composite ownership offsets" => damaged(b -> b.offsets[2] = 0),
        "invalid composite ownership particle index" => damaged(b -> b.particle[1] = 4),
        "in its actual leaf" => damaged(b -> b.particle[1] = 1),
        "contain each particle once" => damaged(b -> (b.species[2] = 1; b.particle[2] = 2)),
    )
end
