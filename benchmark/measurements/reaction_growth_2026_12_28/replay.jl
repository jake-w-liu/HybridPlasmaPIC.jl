using HybridPlasmaPIC
@assert VERSION == v"1.13.5"
@assert startswith(pathof(HybridPlasmaPIC), pwd())
@show pathof(HybridPlasmaPIC)
empty!(ARGS)
append!(ARGS, ["replay", "../before", "equal_pairs", "elastic", "elastic_gas", "gas"])
include(joinpath(pwd(), "benchmark/ionizing_electrostatic.jl"))
for name in ARGS[3:end]
    replay(Symbol(name), "../after")
    for suffix in ("", ".next", ".diagnostics")
        old = deserialize("../before/" * name * suffix)
        new = deserialize("../after/" * name * suffix)
        same(old, new) || error("$name$suffix differs")
    end
    println(name, " agreed across revisions on saved diagnostics, state and next state")
end
