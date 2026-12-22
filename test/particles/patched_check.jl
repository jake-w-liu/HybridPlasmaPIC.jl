# All four patches, with the static analysis of the package.
include("support/patched_copy.jl")
run_patched(
    map(k -> "particles_$k.patch", 1:4),
    [
        "particles/radiation_reaction",
        "particles/kinematics",
        "particles/tier_decisions",
        "models/empic_species",
        "models/paired_empic",
        "models/radiating_empic",
        "test_jet.jl",
        "test_quality.jl",
    ],
)
