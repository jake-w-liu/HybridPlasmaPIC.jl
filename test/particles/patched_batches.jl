# The first two patches: no second accuracy tier and no relativistic batch certificates.
include("support/patched_copy.jl")
const FILES = ("boris", "kinematics", "relativistic", "tier_decisions")
const PATCHES = ["particles_1.patch", "particles_2.patch"]
run_patched(PATCHES, [map(name -> "particles/$name", FILES)..., "models/empic.jl"])
