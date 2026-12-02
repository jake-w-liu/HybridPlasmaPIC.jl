#!/usr/bin/env julia
# Create a closed input directory; no spectra, response, trace or marker arrays are copied.
include("common.jl")

function project_fresh(mode, seed, prep, history, out)
    times = fresh_times(mode)
    new_output(history, out; other_inputs = (prep,)) do tmp
        mkdir(joinpath(tmp, "preparation"))
        mkdir(joinpath(tmp, "histograms"))
        for f in ("run.toml", "complete.toml")
            cp(joinpath(prep, f), joinpath(tmp, "preparation", f))
            cp(joinpath(history, f), joinpath(tmp, f))
        end
        header = bound_history(tmp, seed)
        cutoff = joinpath(prep, "states", CUTOFF_KEY, "checkpoint.toml")
        digest(read(cutoff)) == header.run["prepared_from"]["checkpoint_sha256"] ||
            error("retained history does not descend from $cutoff")
        for k in fresh_hist.(times)
            cp(joinpath(history, "histograms", k), joinpath(tmp, "histograms", k))
        end
        decode_fresh(tmp, mode, seed)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 5 ||
        error("usage: project_fresh.jl initial|observed SEED PREPARATION HISTORY NEW_INPUT_DIR")
    project_fresh(ARGS[1], parse(Int, ARGS[2]), ARGS[3:5]...)
end
