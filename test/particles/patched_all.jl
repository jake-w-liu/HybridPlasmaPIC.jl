# All patches together with every test of the particles.
include("support/patched_copy.jl")
const PARTS = ("1", "2", "3", "4", "bounds", "dead", "tests")
const FILES = [
    "particles/particle_set",
    "particles/loading",
    "particles/sorting",
    "particles/migration",
    "particles/boris",
    "particles/kinematics",
    "particles/relativistic",
    "particles/radiation_reaction",
    "particles/tier_decisions",
    "boundaries/periodic",
    "boundaries/reflecting_wall",
    "boundaries/particle_reservoir",
    "models/empic.jl",
]
run_patched([map(k -> "particles_$k.patch", PARTS)...], FILES)
