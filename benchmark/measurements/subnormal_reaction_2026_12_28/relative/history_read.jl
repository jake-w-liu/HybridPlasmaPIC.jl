include("history.jl")
@assert startswith(pathof(H), pwd())
@testset "Historical and new checkpoints" begin
    for T in (Float32, Float64),
        kind in (:legacy, :roundeddifference, :prescribed, :warm, :tagged, :intermediate)

        kind === :tagged && history(T, kind, :write)
        history(T, kind, :read)
    end
end
