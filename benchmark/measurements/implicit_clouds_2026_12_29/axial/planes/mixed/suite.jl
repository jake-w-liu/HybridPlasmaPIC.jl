include("modal.jl")
include("classes.jl")
include("rebench.jl")
using Test
@testset "Repeated packed response on a 9 by 11 by 13 grid" begin
    for T in (Float32, Float64), mode in (:mixed, :weak), factor in (1, 16)
        ratios = [VacuumComparisons.bench((9, 11, 13), T, mode, T(2), factor) for _ = 1:7]
        println((; T, mode, factor, ratios, median = sort(ratios)[4]))
    end
end
