# Sample only a warmed step. Group the first package frame and the
# caller where it entered the MPI extension, retaining small allocations.
using Profile, Random
include_string(Main, first(split(read("benchmark/pencil_implicit_wave.jl", String), "@testset")))
function sample()
    Random.seed!(124)
    st = make()
    step!(st, st.owners, 1 / 8)
    step!(st, st.owners, 1 / 8)
    GC.gc()
    MPI.Barrier(COMM)
    Profile.Allocs.clear()
    Profile.Allocs.@profile sample_rate = 0.04 step!(st, st.owners, 1 / 8)
    data = Profile.Allocs.fetch()
    totals = Dict{String,Tuple{Int,Int}}()
    for a in data.allocs
        frames = filter(a.stacktrace) do f
            name = replace(String(f.file), '\\' => '/')
            return occursin("/ext/pencil_", name) || (
                endswith(name, ".jl") &&
                occursin("/src/", name) &&
                !occursin("/.julia/", name) &&
                !occursin("/stdlib/", name)
            )
        end
        function short(f)
            string(basename(String(f.file)), ":", f.line)
        end
        ext = findfirst(f -> startswith(basename(String(f.file)), "pencil_"), frames)
        key = isempty(frames) ? "other" : short(first(frames))
        ext === nothing || (key *= " via " * short(frames[ext]))
        n, bytes = get(totals, key, (0, 0))
        totals[key] = (n + 1, bytes + a.size)
    end
    path = joinpath(first(ARGS), "alloc-$RANK.tsv")
    open(path, "w") do io
        println(io, "samples\tbytes\tfile")
        for (k, (n, b)) in sort(collect(totals); by = x -> -x.second[2])
            println(io, n, '\t', b, '\t', k)
        end
    end
    MPI.Barrier(COMM)
end
sample()
