using Serialization: serialize, deserialize
using HybridPlasmaPIC
include(joinpath(pkgdir(HybridPlasmaPIC), "benchmark", "cuda_spectral_implicit_wave.jl"))

const action, directory = ARGS[1:2]
const schema = length(ARGS) == 2 ? 1 : parse(Int, only(ARGS[3:end]))
@assert schema in (1, 2)
@show schema
@assert action in ("write", "read")
action == "write" && mkdir(directory)
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)

function expected_state(s, writer)
    @test s.runtime.cuda == string(writer[1])
    @test s.runtime.cufft == string(writer[2])
    runtime = (;
        s.runtime...,
        cuda = string(Base.pkgversion(CUDA)),
        cufft = string(Base.pkgversion(CUDA.cuFFT)),
    )
    return (; s..., runtime)
end

function check(n, T)
    h = 1 / 8
    path = joinpath(directory, string(T, "-", length(n), "-"))
    writer = map(Base.pkgversion, (CUDA, CUDA.cuFFT))
    action == "write" && (st = init!(wave(n, T, h)))
    for phase = 0:2
        key = path * string(phase)
        if action == "write"
            before = snapshot(st)
            @test before.step === phase
            @test before.schema === schema
            @test before.runtime.cuda == string(writer[1])
            @test before.runtime.cufft == string(writer[2])
            @test any(!iszero, before.fields.E[2])
            save_checkpoint(key * ".raw", st)
            archive_run(key * ".archive", st; rng_seed = 871)
            after = snapshot(step!(st))
            @test after.latest.iterations >= 2
            serialize(key * ".reference", (writer, before, after))
        else
            saved, before, after = deserialize(key * ".reference")
            @test before.schema === after.schema === schema
            @test saved[1] != writer[1]
            old, new = expected_state(before, saved), expected_state(after, saved)
            for (ext, restore!) in ((".raw", load_checkpoint!), (".archive", load_archive!))
                target = wave(n, T, h; empty = true)
                @test restore!(target, key * ext) === target
                @test isequal(snapshot(target), old)
                @test isequal(snapshot(step!(target; dt = 0)), old)
                @test isequal(snapshot(step!(target)), new)
            end
        end
    end
end

@testset "Spectral implicit EM restart $action" begin
    for T in (Float32, Float64), n in ((9,), (9, 9), (9, 9, 9))
        @testset "$n $T" begin
            check(n, T)
        end
        GC.gc()
        CUDA.reclaim()
    end
end
