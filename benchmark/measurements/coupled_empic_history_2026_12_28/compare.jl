using HybridPlasmaPIC, Serialization, Test
const H = HybridPlasmaPIC
@show VERSION pathof(H) Threads.nthreads()
baseline, candidate = ARGS
@testset "Saved state and subsequent interval" begin
    files = sort(filter(endswith(".raw"), readdir(baseline)))
    @test length(files) == 10
    for f in files
        base = joinpath(baseline, splitext(f)[1])
        now = joinpath(candidate, splitext(f)[1])
        @testset "$f" begin
            a, b = deserialize(base * ".raw"), deserialize(now * ".raw")
            @test H._ec_identical(a, b)
            @test H._ec_identical(a, load_archive(base * ".arc").state)
            @test H._ec_identical(b, load_archive(now * ".arc").state)
            @test H._ec_identical(deserialize(base * ".ref"), deserialize(now * ".ref"))
        end
        GC.gc(true)
    end
end
