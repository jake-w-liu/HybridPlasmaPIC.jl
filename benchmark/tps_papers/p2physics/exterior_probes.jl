#!/usr/bin/env julia
using HybridPlasmaPIC: TPSOpenKinetics as K
using LinearAlgebra

function generate_exterior(dest)
    (ispath(dest) || islink(dest)) && error("new output directory required")
    mktempdir(dirname(dest)) do stage
        for es in (false, true), nx in (24, 32)
            e = K.half_range_exterior(; nx, electrostatic = es)
            name = "$(es ? "poisson" : "maxwell")_N$nx"
            write(joinpath(stage, name * "_rule.f64"), hcat(e.nodes, e.weights))
            for (i, s) in enumerate((0.031 + 0.807im, 0.047 + 0.936im)), face in (:left, :right)
                sc = K.scattering(e, s, face)
                write(joinpath(stage, "$(name)_$(i)_$face.c128"), sc.reflection)
                println(
                    name,
                    " ",
                    s,
                    " ",
                    face,
                    " ||R||=",
                    norm(sc.reflection),
                    " subspace error=",
                    sc.invariance_residual,
                    " relation=",
                    sc.relation_residual,
                )
            end
        end
        mv(stage, dest)
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: exterior_probes.jl NEW_DIRECTORY")
    generate_exterior(abspath(only(ARGS)))
end
