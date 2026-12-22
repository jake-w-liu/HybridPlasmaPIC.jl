# The last two patches: near-light velocities without big integers and no radiation tail.
include("support/patched_copy.jl")
const PATCHES = ["particles_3.patch", "particles_4.patch"]
run_patched(PATCHES, ["particles/radiation_reaction", "models/radiating_empic"])
