# Separate the four file operations from particle growth and initialization.
# Replay each complete history once before timing repeated operations.
@assert length(ARGS) == 3 && ARGS[1] == "replay" && ARGS[3] == "pair_box"
include("../../empic_restart.jl")

function isolated(directory)
    path = joinpath(ARGS[2], "pair_box")
    saved = deserialize(path)
    original, destination = build(:pair_box), build(:pair_box)
    load_checkpoint!(original..., path)
    load_checkpoint!(destination..., path)
    raw, archive = joinpath(directory, "raw"), joinpath(directory, "archive")
    state() = HybridPlasmaPIC._checkpoint_state(destination...)
    println("operation\tsample\tms\tgc_ms\tbytes\tpeak_bytes")
    for (name, operation, readback) in (
        ("save", () -> save_checkpoint(raw, original...), () -> deserialize(raw)),
        ("load", () -> load_checkpoint!(destination..., raw), state),
        (
            "archive",
            () -> archive_run(archive, original...; rng_seed = 7),
            () -> HybridPlasmaPIC.load_run(archive).state,
        ),
        ("restore", () -> load_archive!(destination..., archive), state),
    )
        for sample = 0:15
            result = @timed operation()
            @assert same(saved, readback())
            sample == 0 && continue
            row = (name, sample, 1000result.time, 1000result.gctime, result.bytes, Sys.maxrss())
            println(join(row, '\t'))
            flush(stdout)
        end
    end
end

mktempdir(isolated)
