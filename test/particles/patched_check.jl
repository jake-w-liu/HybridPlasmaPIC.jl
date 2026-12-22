# All three patches, with the static analysis of the package.
include("support/patched_copy.jl")
run_patched(
    ["particles_1.patch", "particles_2.patch", "particles_3.patch"],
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
