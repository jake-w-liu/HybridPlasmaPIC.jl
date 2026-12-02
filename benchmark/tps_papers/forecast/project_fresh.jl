#!/usr/bin/env julia
# Create a closed input directory; no spectra, response, trace or marker arrays are copied.
include("common.jl")

function project_fresh(mode, seed, pin, prep, history, out)
    times = fresh_times(mode)
    new_output(history, out; other_inputs = (prep,)) do tmp
        mkdir(joinpath(tmp, "preparation"))
        mkdir(joinpath(tmp, "histograms"))
        for f in ("run.toml", "complete.toml")
            cp(joinpath(prep, f), joinpath(tmp, "preparation", f))
            cp(joinpath(history, f), joinpath(tmp, f))
        end
        digest(read(joinpath(tmp, "complete.toml"))) == pin ||
            error("branch completion SHA-256 differs from the trusted receipt for seed $seed")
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
    length(ARGS) == 6 || error(
        "usage: project_fresh.jl initial|observed SEED TRUSTED_COMPLETION_SHA256 PREPARATION HISTORY NEW_INPUT_DIR",
    )
    project_fresh(ARGS[1], parse(Int, ARGS[2]), ARGS[3:end]...)
end
