module Probe
const parent = popfirst!(ARGS)
push!(ARGS, "fixed")
include("drift.jl")
empty!(ARGS)
end

module Motion
const study = "benchmark/measurements/reaction_growth_2026_12_28/residence/histories"
include(joinpath(pwd(), study, "planes/mixing/variation/clock/contrast/motion.jl"))
end

module Costs
push!(ARGS, Main.Probe.parent)
include("paired_cost.jl")
empty!(ARGS)
end
