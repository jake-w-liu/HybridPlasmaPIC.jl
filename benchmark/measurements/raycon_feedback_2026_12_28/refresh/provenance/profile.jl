using HybridPlasmaPIC, Test, LinearAlgebra
function run_sample()
    dir = dirname(dirname(pathof(HybridPlasmaPIC)))
    @show VERSION dir Threads.nthreads() BLAS.get_num_threads()
    for i = 0:24
        methods = (:commit, :metadata, :cpu, :toml)
        for name in (iseven(i) ? methods : reverse(methods))
            b = @timed if name === :commit
                try
                    readchomp(pipeline(`git -C $dir rev-parse HEAD`; stderr = devnull))
                catch
                    "unknown"
                end
            elseif name === :metadata
                capture_metadata(; rng_seed = 1).git_commit
            elseif name === :cpu
                first(Sys.cpu_info()).model
            else
                map(
                    p -> HybridPlasmaPIC._file_content_hash(joinpath(dir, p)),
                    ("Project.toml", "Manifest.toml"),
                )
            end
            if name === :commit || name === :metadata
                @test b.value == (isempty(ARGS) ? "unknown" : only(ARGS))
            end
            println("profile,", i, ",", name, ",", b.time, ",", b.bytes, ",", b.gctime)
        end
    end
end
@testset "Provenance in a plain source distribution" begin
    run_sample()
end
