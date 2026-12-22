# The first patch with and without one error bound for the three components of each stage.
include("support/patched_copy.jl")
const MEASURED = ["particles/tier_decisions", "models/empic.jl"]
run_patched(["particles_1.patch"], MEASURED)
run_patched(["particles_1.patch", "particles_bounds.patch"], [MEASURED; "particles/boris"])
