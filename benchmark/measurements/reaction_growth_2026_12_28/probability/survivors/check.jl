# Run each driver with its own namespace. Reuse only the Julia process.
push!(ARGS, "check")
for (index, name) in enumerate(("probe", "product", "enumerate", "stress", "late", "independent"))
    println("Checking ", name)
    flush(stdout)
    target = @eval Main module $(Symbol("ReactionCheck", index)) end
    Base.include(target, joinpath(@__DIR__, name * ".jl"))
    flush(stdout)
end
