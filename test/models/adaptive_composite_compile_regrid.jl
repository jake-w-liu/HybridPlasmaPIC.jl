# Temporary: the time of a regrid to a number of refinements that was not used before, and of
# the search for shared storage.
using HybridPlasmaPIC, Test
include("support/source_changes.jl")
function build(n, cells = ())
    species = [ParticleSet{2,Float64}(1; q = 1, m = 1)]
    ion = only(species)
    foreach((a, x) -> a[1] = x, (ion.x..., ion.weight), (n / 2 + 1 / 4, n / 2 + 1 / 2, 1.0))
    base = CartesianAMRHierarchy((n, n), (Float64(n), Float64(n)), cells)
    clouds = YeeTriangularCloud.((1 / 16, 1 / 8))
    return init!(AdaptiveCompositeElectrostaticPIC(base, species; clouds), species), species
end
short(t) = round(t; digits = 4)
function regrids(counts, label)
    cells = [(0, (i, j)) for i = 1:8 for j = 1:8]
    st, species = build(8, cells[1:1])
    for n in counts
        make = @elapsed mesh = CartesianAMRHierarchy((8, 8), (8.0, 8.0), cells[1:n])
        move = @elapsed regrid!(st, species, mesh)
        println("REGRID $label $n refinements: mesh $(short(make)) s, regrid $(short(move)) s")
    end
end
function storage(label)
    for n in (8, 8, 16, 32)
        st, species = build(n)
        step!(st, species, 1 / 64)
        step = @elapsed step!(st, species, 1 / 64)
        arrays = H._ace_live_arrays(st, species)
        H._ace_independent(arrays)
        check = @elapsed H._ace_independent(arrays)
        println(
            "STORAGE $label $n x $n cells: $(length(arrays)) arrays, check $(short(check)) s, ",
            "step $(short(step)) s",
        )
    end
    mesh = CartesianAMRHierarchy((64, 64), (64.0, 64.0))
    arrays = H._camr_arrays(mesh)
    H._ace_independent(arrays)
    check = @elapsed H._ace_independent(arrays)
    println("STORAGE $label 64 x 64 cells, mesh only: $(length(arrays)) arrays, $(short(check)) s")
end
@testset "regrids" begin
    # Neither block has met the counts of the other one.
    regrids([9, 10, 11, 9, 10, 11, 9, 10, 11], "source")
    storage("source")
    without_counts()
    Base.invokelatest(regrids, [12, 13, 14, 12, 13, 14, 12, 13, 14], "changed")
    without_pairs()
    Base.invokelatest(storage, "changed")
    @test true
end
