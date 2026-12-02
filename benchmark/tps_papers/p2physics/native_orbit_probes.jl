#!/usr/bin/env julia
include("orbit_probes.jl")

function native_orbits(grid)
    grid == "reference" && return K.orbit_model()
    grid == "coarse" || throw(ArgumentError("grid must be coarse or reference"))
    return K.orbit_model(;
        n = 24,
        degree = 5,
        orbit_degree = 5,
        energy_order = 10,
        energy_panel_width = 5.0,
    )
end
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: native_orbit_probes.jl coarse|reference NEW_DIRECTORY")
    g = @time native_orbits(ARGS[1])
    println("native geometry: ", length(g.trapped), " trapped, ", length(g.passing), " passing")
    flush(stdout)
    orbit_probes(g, abspath(ARGS[2]))
end
