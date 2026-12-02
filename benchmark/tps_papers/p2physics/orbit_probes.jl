#!/usr/bin/env julia
using HybridPlasmaPIC: TPSOpenKinetics as K
using LinearAlgebra

function orbit_probes(g, dest)
    (ispath(dest) || islink(dest)) && error("new output directory required")
    m = g.ds * g.n
    F = [sin(i * (0.013 * r)) + im * cos(i * (0.021 * r)) for i = 1:5m, r = 1:2]
    mktempdir(dirname(dest)) do stage
        write(joinpath(stage, "field.c128"), F)
        for pop in (:trapped, :passing, :beam, :plateau)
            n = K.orbit_density(g; population = pop)
            write(joinpath(stage, "density_$pop.f64"), n)
            println(pop, " density integral: ", sqrt(32 / g.n) * sum(n[1:g.ds:end]))
        end
        for (i, s) in enumerate((0.031 + 0.807im, 0.047 + 0.936im))
            jr = K.orbit_action(g, s, F; population = :trapped)
            jp = K.orbit_action(g, s, F; population = :passing)
            jbeam = K.orbit_action(g, s, F; population = :beam)
            jplateau = K.orbit_action(g, s, F; population = :plateau)
            err = norm(jr - jbeam - jplateau) / norm(jr)
            err < 2e-11 || error("orbit current budget: $err")
            traces = K.passing_traces(g, s)
            for (label, a) in
                pairs((; trapped = jr, passing = jp, beam = jbeam, plateau = jplateau, traces...))
                write(joinpath(stage, "$(label)_$i.c128"), a)
                println(s, " ", label, " norm=", norm(a))
            end
            println("component sum relerr=", err)
        end
        mv(stage, dest)
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: orbit_probes.jl GEOMETRY NEW_OUTPUT_DIR")
    orbit_probes(K.read_orbit_geometry(ARGS[1]), abspath(ARGS[2]))
end
