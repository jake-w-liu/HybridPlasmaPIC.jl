# Cross-version histories use the same particle and field seeds as the
# dispersion tests. Run each reader in a fresh process on the other release.
include("setup.jl")

module Cross
using HybridPlasmaPIC
using Serialization: serialize, deserialize
include(joinpath(pkgdir(HybridPlasmaPIC), "benchmark", "cuda_spectral_implicit_wave.jl"))

const versions = map(Base.pkgversion, (CUDA, CUDA.cuFFT))

function current_runtime(state, writer)
    @test state.runtime.cuda == string(writer[1])
    @test state.runtime.cufft == string(writer[2])
    runtime = (; state.runtime..., cuda = string(versions[1]), cufft = string(versions[2]))
    return (; state..., runtime)
end

function check(action, directory, n, T, variable_dt)
    h = T(1 / 8)
    n_sub = 3
    schema = variable_dt ? 6 : 5
    path = joinpath(directory, string(schema, "-", T, "-", length(n), "-"))
    action == "write" && (st = init!(wave(n, T, h; variable_dt, n_sub)))
    for phase = 0:2
        dt = variable_dt ? T((1 / 10, 3 / 16, 1 / 7)[phase+1]) : h
        key = path * string(phase)
        if action == "write"
            before = snapshot(st)
            @test before.step === phase
            @test before.schema === schema
            @test before.configuration.n_sub === n_sub
            @test any(!iszero, before.fields.E[2])
            save_checkpoint(key * ".raw", st)
            archive_run(key * ".archive", st; rng_seed = 871)
            after = snapshot(step!(st; dt))
            @test after.latest.iterations >= 2
            serialize(key * ".reference", (versions, before, after))
        else
            saved, before, after = deserialize(key * ".reference")
            @test before.schema === after.schema === schema
            @test saved[1] != versions[1]
            old, new = current_runtime(before, saved), current_runtime(after, saved)
            for (ext, restore!) in ((".raw", load_checkpoint!), (".archive", load_archive!))
                target = wave(n, T, h; empty = true, variable_dt, n_sub)
                @test restore!(target, key * ext) === target
                @test isequal(snapshot(target), old)
                @test isequal(snapshot(step!(target; dt = 0)), old)
                @test isequal(snapshot(step!(target; dt)), new)
            end
        end
    end
end

function run(action, directory)
    @assert action in ("write", "read")
    action == "write" && mkdir(directory)
    @testset "Common substep $action" begin
        for T in (Float32, Float64), n in ((9,), (9, 9), (9, 9, 9)), variable in (false, true)
            @testset "$T $n $variable" begin
                check(action, directory, n, T, variable)
            end
            GC.gc()
            CUDA.reclaim()
        end
    end
end

@assert !isempty(ARGS) && iseven(length(ARGS))
for i = 1:2:length(ARGS)
    run(ARGS[i], ARGS[i+1])
end

end
