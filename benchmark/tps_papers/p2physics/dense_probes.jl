#!/usr/bin/env julia
include("native_orbit_probes.jl")

function dense_probe(grid, dest)
    (ispath(dest) || islink(dest)) && error("new output directory required")
    g = native_orbits(grid)
    m = g.n * g.ds
    s = 0.031 + 0.807im
    F = [sin(i * (0.013 * r)) + im * cos(i * (0.021 * r)) for i = 1:5m, r = 1:2]
    mktempdir(dirname(dest)) do stage
        for pop in (:trapped, :passing)
            matrix = @time K.orbit_matrix(g, s; population = pop)
            direct = K.orbit_action(g, s, F; population = pop)
            err = norm(matrix * F - direct) / norm(direct)
            println(pop, " dense vs causal sweep on two probes: ", err, " shape=", size(matrix))
            flush(stdout)
            isfinite(err) && err < 2e-11 || error("dense physical response disagrees with sweep")
            write(joinpath(stage, "$pop.c128"), matrix)
        end
        mv(stage, dest)
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: dense_probes.jl coarse|reference NEW_DIRECTORY")
    dense_probe(ARGS[1], abspath(ARGS[2]))
end
