#!/usr/bin/env julia
using HybridPlasmaPIC: TPSTrapped as T

function generate_trapped(destination)
    dest = abspath(destination)
    (ispath(dest) || islink(dest)) && throw(ArgumentError("new output directory required: $dest"))
    source = T.reference_source()
    finer = T.reference_source(; atol = 2e-13)
    mktempdir(dirname(dest)) do stage
        open(joinpath(stage, "density.csv"), "w") do io
            println(io, "x,phi,electric,electron_density,ion_density")
            for x in range(-16.0, 16.0; length = 801)
                p = T.densities(source, x)
                q = T.densities(finer, x)
                p.ion > 0 && abs(q.electron - p.electron) < 5e-12 ||
                    error("density unresolved or nonpositive at x=$x")
                println(io, join((x, p.phi, p.electric, p.electron, p.ion), ','))
            end
        end
        open(joinpath(stage, "beam.csv"), "w") do io
            println(io, "x,vx,beam_parallel_distribution")
            for x in range(-12.0, 12.0; length = 181), v in range(-0.31, 0.31; length = 181)
                row = T.beam_parallel(source, x, v)
                row >= 0 && abs(row - T.beam_parallel(finer, x, v)) < 5e-12 ||
                    error("invalid beam at ($x,$v)")
                println(io, join((x, v, row), ','))
            end
        end
        mv(stage, dest)
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: generate.jl NEW_OUTPUT_DIR")
    generate_trapped(only(ARGS))
end
