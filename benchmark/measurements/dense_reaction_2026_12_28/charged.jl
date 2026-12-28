include("verify.jl")
module ChargedThreshold
push!(empty!(ARGS), joinpath(@__DIR__, "charged", "nonlinear"))
include("src/benchmark/measurements/charged_ionization_2026_12_28/threshold.jl")
end
module ChargedPassage
push!(empty!(ARGS), joinpath(@__DIR__, "charged", "passage"))
include("src/benchmark/measurements/charged_ionization_2026_12_28/passage.jl")
end
module ChargedWave
push!(empty!(ARGS), joinpath(@__DIR__, "charged", "verified"))
include("src/benchmark/measurements/charged_ionization_2026_12_28/wave.jl")
end
module Case49
include("src/validation/49_reaction_statistics/run.jl")
@time stats = case_49_reaction_statistics(joinpath(@__DIR__, "charged"))
@assert length(stats) == 64 && all(s -> s.status == "pass", stats)
@assert read(joinpath(@__DIR__, "49_reaction_statistics.csv")) ==
        read(joinpath(@__DIR__, "charged", "49_reaction_statistics.csv"))
println("Case 49 pass 64 checks, byte-identical to baseline")
end
@show Sys.maxrss()
