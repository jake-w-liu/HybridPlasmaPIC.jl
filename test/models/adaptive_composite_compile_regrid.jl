# Temporary: the time of a regrid to a number of refinements that was not used before.
using HybridPlasmaPIC, Test
include("support/source_changes.jl")
function regrids(counts, label)
    cells = [(0, (i, j)) for i = 1:8 for j = 1:8]
    ion = ParticleSet{2,Float64}(1; q = 1, m = 1)
    foreach((a, x) -> a[1] = x, (ion.x..., ion.weight), (4.25, 4.5, 1.0))
    base = CartesianAMRHierarchy((8, 8), (8.0, 8.0), cells[1:1])
    clouds = YeeTriangularCloud.((1 / 16, 1 / 8))
    st = init!(AdaptiveCompositeElectrostaticPIC(base, [ion]; clouds), [ion])
    for n in counts
        make = @elapsed mesh = CartesianAMRHierarchy((8, 8), (8.0, 8.0), cells[1:n])
        move = @elapsed regrid!(st, [ion], mesh)
        make, move = round.((make, move); digits = 3)
        println("REGRID $label $n refinements: mesh $make s, regrid $move s")
    end
end
@testset "regrids" begin
    counts = [9, 10, 11, 9, 10, 11, 9, 10, 11, 40, 41, 40, 41, 40]
    regrids(counts, "source")
    without_counts()
    Base.invokelatest(regrids, counts, "changed")
    @test true
end
