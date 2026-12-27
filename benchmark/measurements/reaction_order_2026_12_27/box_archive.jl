# Isolate the expensive three-dimensional archive operation. Validate
# the same source restart first. Time only the subsequent archive calls.
@assert length(ARGS) == 3 && ARGS[1] == "replay" && ARGS[3] == "pair_box"
include("../../empic_restart.jl")

function archives(directory)
    path = joinpath(ARGS[2], "pair_box")
    saved = deserialize(path)
    source = build(:pair_box)
    load_checkpoint!(source..., path)
    archive = joinpath(directory, "state")
    println("sample\tms\tgc_ms\tbytes\tfile_bytes\tpeak_bytes")
    for sample = 0:15
        result = @timed archive_run(archive, source...; rng_seed = 7)
        @assert same(saved, HybridPlasmaPIC.load_run(archive).state)
        sample == 0 && continue
        row = (
            sample,
            1000result.time,
            1000result.gctime,
            result.bytes,
            filesize(archive),
            Sys.maxrss(),
        )
        println(join(row, '\t'))
        flush(stdout)
    end
end

mktempdir(archives)
