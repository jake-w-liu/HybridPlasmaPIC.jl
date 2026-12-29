include("wide.jl")
include("hist.jl")
using Main.TestSupport
using Main.TestSupport: ReportedTestSet
@testset ReportedTestSet "P18 serial" begin
    for file in (
        "test/utils/krylov_solvers.jl",
        "test/models/implicit_em.jl",
        "test/models/implicit_em_moments.jl",
        "benchmark/measurements/implicit_dc_2026_12_28/beams/onepair.jl",
        "benchmark/measurements/implicit_dc_2026_12_28/beams/boundsaudit.jl",
    )
        sandbox = @eval Main module $(Symbol("p18_", replace(file, r"\W" => "_"))) end
        @testset "$file" begin
            Base.include(sandbox, joinpath(pwd(), file))
        end
    end
end
