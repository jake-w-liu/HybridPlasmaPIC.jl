using HybridPlasmaPIC, LinearAlgebra, Test
include(joinpath(pwd(), "test", "support", "TestSupport.jl"))
module Feedback
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
const R = H.Raycon
const Q = Rational{BigInt}
let f = joinpath(pwd(), "test", "raycon", "annulus_feedback.jl")
    lines = readlines(f)
    a = findfirst(startswith("function plasma"), lines)
    b = findfirst(startswith("const STEP ="), lines)
    include_string(@__MODULE__, join(vcat(lines[9:61], lines[a:b]), "\n"), f)
end
const PLAIN = setup(DEUTERIUM)
const KELVIN = ions(PLAIN).ray.temperature
end
module Oracle
include(joinpath(@__DIR__, "oracle.jl"))
end
