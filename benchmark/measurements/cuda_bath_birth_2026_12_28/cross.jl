using Serialization: serialize, deserialize
include("source.jl")
const action, directory = ARGS
@assert action in ("write", "read")
action == "write" && mkdir(directory)

function expected(s, versions)
    @test s.runtime.cuda == string(versions[1])
    @test s.runtime.cufft == string(versions[2])
    runtime = (;
        s.runtime...,
        cuda = string(Base.pkgversion(CUDA)),
        cufft = string(Base.pkgversion(CUDA.cuFFT)),
    )
    return (; s..., runtime)
end
function compare(n, T, kind; order = :bath_then_birth)
    label = order === :birth_then_bath ? "immediate-" : ""
    prefix = joinpath(directory, string(label, T, "-", length(n), "-", kind, "-"))
    versions = map(Base.pkgversion, (CUDA, CUDA.cuFFT))
    action == "write" && (st = make(n, T, kind; order))
    for k = 0:3
        path = prefix * string(k)
        if action == "write"
            a = snapshot(st)
            expected_schema = (kind === :pairs ? 14 : 15) + (order === :birth_then_bath ? 2 : 0)
            @test a.step == k && a.schema == expected_schema
            save_checkpoint(path * ".raw", st)
            archive_run(path * ".archive", st; rng_seed = 94)
            b = snapshot(step!(st))
            @test b.step == k + 1
            @test length(b.species[1].id) > 0
            @test b.bath_source.previous_work === a.bath_source.total_work
            serialize(path * ".reference", (versions, a, b))
        else
            writer, a, b = deserialize(path * ".reference")
            @test writer[1] != versions[1]
            old, new = expected(a, writer), expected(b, writer)
            for (ext, restore!) in ((".raw", load_checkpoint!), (".archive", load_archive!))
                st = make(n, T, kind; counts = (2, 3), order)
                @test restore!(st, path * ext) === st
                @test isequal(snapshot(st), old)
                @test isequal(snapshot(step!(st; dt = 0)), old)
                @test isequal(snapshot(step!(st)), new)
            end
        end
    end
end
@testset "Finite supply with velocity bath $action" begin
    for T in (Float32, Float64), n in ((7,), (7, 5), (7, 5, 3)), kind in (:pairs, :photo)
        @testset "$T $n $kind" begin
            compare(n, T, kind)
        end
        GC.gc()
        CUDA.reclaim()
    end
end
