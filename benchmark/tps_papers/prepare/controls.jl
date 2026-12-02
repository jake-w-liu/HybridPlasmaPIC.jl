#!/usr/bin/env julia
# Pairwise fall-duration and stochastic step sensitivity, all from the same
# freshly prepared seed-744 cutoff. NO archived particles/checkpoints.
include("generate.jl")
function sensitivity(root, prepared, out)
    newdir(out, root)
    c = TOML.parsefile(joinpath(prepared, "checkpoint.toml"))
    c["seed"] == 744 && c["t"] == 160.0 || error("requires a fresh seed-744 preparation at cutoff")
    table = P.HeatTable()
    for (case, fall, dt) in
        (("halfstep", "0.15", 0.00125), ("original", "0.3", 0.005), ("slow", "0.5", 0.0025))
        parent = mkdir(joinpath(out, case))
        for mode in ("history", "reset")
            branch(root, prepared, joinpath(parent, mode), mode, fall, dt, table)
        end
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 3 || error("usage: controls.jl PRIORITY3_COMPLETE CHECKPOINT NEW_DIRECTORY")
    sensitivity(ARGS...)
end
