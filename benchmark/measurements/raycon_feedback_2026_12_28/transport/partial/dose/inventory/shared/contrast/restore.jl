# Compare only the operation that exceeded its cost limit in A253.
using HybridPlasmaPIC, Test, Serialization, LinearAlgebra
const data = abspath(only(ARGS))
empty!(ARGS)
push!(ARGS, "before", data)
text = read(joinpath(@__DIR__, "..", "inventory.jl"), String)
Base.include_string(Main, first(split(text, "function damage")), "inventory_setup.jl")
Base.include_string(
    Main,
    "function same(" * first(split(last(split(text, "function same(")), "function bounds(")),
    "same.jl",
)
function measure()
    spec = only(filter(c -> c[2] == :joint, CASES))
    path = joinpath(data, "before", "joint_1.raw")
    expected = deserialize(path)
    for trial = 0:25
        dest = initrun(spec...)
        GC.gc(false)
        cost = @timed load_checkpoint!(dest..., path)
        @test same(H._checkpoint_state(dest...), expected)
        println("raw,", join((trial, cost.time, cost.bytes, cost.gctime, Int(Sys.maxrss())), ","))
    end
end
@testset "Joint ion restore from the same opening file" begin
    measure()
end
