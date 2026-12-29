using HybridPlasmaPIC, Test
@assert !haskey(ENV, "PMI_RANK") &&
        !haskey(ENV, "HPIC_SEEDED_DEFINITION") &&
        !haskey(ENV, "HPIC_SEEDED_FAULTS")
@assert isempty(get(ENV, "HPIC_TEST_QUEUE", "")) && get(ENV, "HPIC_TEST_SHARE", "1/1") == "1/1"
@assert isdefined(HybridPlasmaPIC, :_tah_ray_unlogged_remainder) &&
        isdefined(HybridPlasmaPIC, :_tah_rf_opening_inventory)
append!(
    ARGS,
    [
        "raycon",
        "electrons/annulus_rf_heating",
        "models/toroidal_annulus",
        "meshes/toroidal_annulus",
        "initial_conditions/toroidal_annulus",
    ],
)
include(joinpath(pwd(), "test", "runtests.jl"))
println((; peak = Int(Sys.maxrss())))
