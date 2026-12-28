include("history.jl")
@assert startswith(pathof(H), pwd())
for T in (Float32, Float64)
    history(T, :intermediate, :write)
end
