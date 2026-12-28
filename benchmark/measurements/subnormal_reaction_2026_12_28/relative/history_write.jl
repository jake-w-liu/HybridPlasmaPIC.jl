include("history.jl")
@assert startswith(pathof(H), pwd())
for T in (Float32, Float64), kind in (:legacy, :roundeddifference, :prescribed, :warm)
    history(T, kind, :write)
end
