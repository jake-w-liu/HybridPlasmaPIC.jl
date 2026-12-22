# Tests of the tools that the validation cases share, and of the runners of cases 35 and 37.
# The test of the plots, plots.jl, needs PlotlySupply and is run by hand.
using Test

@testset "Tools of the validation cases" begin
    for name in (
        "electrostatic_kinetic_damping",
        "mode_history",
        "oblique_hall_history",
        "parallel_wave_history",
        "peak_frequency",
        "reference_provenance",
    )
        include("$name.jl")
    end
end
