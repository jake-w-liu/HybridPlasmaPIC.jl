# Nested refinement of an interval.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC

# Four cells of width 2. Cells 2 and 3 split into patch 2 and its middle two cells into patch 3.
nested() = StaticAMRHierarchy1D(4, 8.0, ((1, 2, 3), (2, 2, 3)))

@testset "Nested patches share one list of leaves and nodes" begin
    mesh = nested()
    @test mesh.vertices == [0, 2, 3, 7 // 2, 4, 9 // 2, 5, 6, 8]
    @test mesh.widths == [2, 1, 1 // 2, 1 // 2, 1 // 2, 1 // 2, 1, 2]
    # A node owns half of each cell beside it.
    @test mesh.dual_volumes == [1, 3 // 2, 3 // 4, 1 // 2, 1 // 2, 1 // 2, 3 // 4, 3 // 2, 1]
    @test mesh.owner_patch == [1, 2, 3, 3, 3, 3, 2, 1]
    @test mesh.owner_cell == [1, 1, 1, 2, 3, 4, 4, 4]
    # The nodes at 2, 3, 5 and 6 separate two levels.
    @test mesh.interfaces == [2, 3, 7, 8]
    patches = [(p.parent, p.level, p.first, p.ncell) for p in mesh.patches]
    @test patches == [(0, 0, 0, 4), (1, 1, 2, 4), (2, 2, 6, 4)]
    base = mesh.patches[1]
    @test base.valid == [true, false, false, true] == .!base.covered
    @test base.leaf_index == [1, 0, 0, 8] && base.nodes == [1, 2, 5, 8, 9]
    @test (base.leaf_first, base.leaf_last) == ([1, 2, 5, 8], [1, 4, 7, 8])
    @test mesh.patches[2].nodes == [2, 3, 5, 7, 8] && mesh.patches[3].nodes == 3:7
    # Thirds are exact, although neither precision holds them.
    @test StaticAMRHierarchy1D(3, 1.0f0).vertices == [0, 1 // 3, 2 // 3, 1]
end

@testset "A node belongs to the leaf on its right" begin
    mesh = nested()
    leaf(x) = H._static_amr_leaf(mesh, H._exact_rational(x))
    points = (nextfloat(0.0), 2.0, prevfloat(3.0), 3.0, 4.25, prevfloat(8.0))
    @test leaf.(points) == (1, 2, 2, 3, 5, 8)
end

@testset "Invalid refinements and changed meshes are refused" begin
    build(refinements; n = 4, L = 8.0) = StaticAMRHierarchy1D(n, L, refinements)
    check_inputs(
        "must fit Int and be >=2" => () -> build((); n = 1),
        "length must be finite and positive" => () -> build((); L = Inf),
        "ordered tuple or vector" => () -> build(1),
        "must be (parent, first_cell, last_cell)" => () -> build(((1, 2),)),
        "positive Int-sized" => () -> build(((1, 0, 1),)),
        "must precede its child" => () -> build(((2, 1, 1),)),
        "cover existing parent cells" => () -> build(((1, 2, 5),)),
        "sibling refinements must not overlap" => () -> build(((1, 2, 2), (1, 2, 3))),
        "2:1 balance" => () -> build(((1, 2, 2), (2, 1, 1))),
        "strictly inside (0,L)" => () -> H._static_amr_leaf(nested(), H._exact_rational(0)),
        "strictly inside (0,L)" => () -> H._static_amr_leaf(nested(), H._exact_rational(8)),
    )
    for name in (:vertices, :widths, :dual_volumes, :owner_patch, :owner_cell, :interfaces)
        mesh = nested()
        getfield(mesh, name)[1] += 1
        @test_throws "$name cache changed" H._static_amr_validate(mesh)
    end
    mesh = nested()
    @test H._static_amr_validate(mesh) === nothing
    mesh.patches[2].nodes[1] = 1
    @test_throws "patch nodes cache changed" H._static_amr_validate(mesh)
    pop!(mesh.patches)
    @test_throws "patch cache changed" H._static_amr_validate(mesh)
end
