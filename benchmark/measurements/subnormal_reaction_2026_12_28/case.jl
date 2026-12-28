include("setup.jl")
using SHA
include(joinpath(pkgdir(HybridPlasmaPIC), "validation", "49_reaction_statistics", "run.jl"))
@time stats = case_49_reaction_statistics(mkpath(only(ARGS)))
@show length(stats) count(s -> s.status == "pass", stats) Sys.maxrss()
@assert length(stats) == 64 && all(s -> s.status == "pass", stats)
println(bytes2hex(sha256(read(joinpath(only(ARGS), "49_reaction_statistics.csv")))))
