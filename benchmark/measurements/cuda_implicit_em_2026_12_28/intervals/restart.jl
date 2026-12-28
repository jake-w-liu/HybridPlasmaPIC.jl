# Each process reads or writes a pair of schema-specific directories.
# Historical snapshots must be made in their own original releases.
using HybridPlasmaPIC
const action, first_directory, second_directory, first_schema = ARGS
const initial = parse(Int, first_schema)
@assert initial in (1, 3)
@assert initial == 3 || action == "read"
const driver = joinpath(@__DIR__, "..", "cross.jl")
module First
const ARGS = [Main.action, Main.first_directory, string(Main.initial)]
include(Main.driver)
end
module Second
const ARGS = [Main.action, Main.second_directory, string(Main.initial + 1)]
include(Main.driver)
end
