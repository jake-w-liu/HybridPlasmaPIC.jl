# The first patch: no second accuracy tier.
include("support/patched_copy.jl")
const FILES = ("boris", "kinematics", "relativistic", "tier_decisions")
run_patched(["particles_1.patch"], [map(name -> "particles/$name", FILES)...])
