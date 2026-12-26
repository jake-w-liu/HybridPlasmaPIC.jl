# Tests of the shared validation tools and the runners of cases 25, 28–30,
# 32, 35, 37 and 41 to 50.
# The test of the plots, plots.jl, needs PlotlySupply and is run by hand.
using Test

@testset "Tools of the validation cases" begin
    for name in (
        "anisotropic_growth",
        "collision_split_order",
        "collisional_relaxation",
        "electrostatic_kinetic_damping",
        "mode_history",
        "oblique_hall_history",
        "open_hall_shock",
        "parallel_wave_history",
        "peak_frequency",
        "perpendicular_shock",
        "preisser_shock",
        "reaction_statistics",
        "coupled_error_control",
        "reconnection_flux",
        "reference_provenance",
        "temperature_gradient",
        "toroidal_annulus_walls",
    )
        include("$name.jl")
    end
end
