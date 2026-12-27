# Compare the archived state separately from the run's provenance.
using HybridPlasmaPIC, Serialization
include("../../source_restart.jl")

function encoded_size(metadata)
    io = IOBuffer()
    serialize(io, metadata)
    return position(io)
end

function compare_archives(left, right, n)
    files = filter(f -> endswith(f, ".archive"), readdir(left))
    @assert length(files) == n
    for file in files
        paths = joinpath.((left, right), file)
        a, b = load_archive.(paths)
        @assert same(a.state, b.state)
        changes = filter(k -> getfield(a.meta, k) != getfield(b.meta, k), fieldnames(RunMetadata))
        @assert all(k -> k in (:git_commit, :timestamp), changes)
        extra = filesize(paths[2]) - filesize(paths[1])
        @assert extra == encoded_size(b.meta) - encoded_size(a.meta)
        row = (file, a.meta.git_commit, b.meta.git_commit, extra)
        println(join(row, '\t'))
    end
end

prior, current, mixed_prior, mixed_current = ARGS
println("file\tprior_revision\tcurrent_revision\textra_metadata_bytes")
compare_archives(prior, current, 18)
compare_archives(mixed_prior, mixed_current, 2)
