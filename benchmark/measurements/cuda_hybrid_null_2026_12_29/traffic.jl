# Reuse the same wave without instrumenting any array copy methods.
let source = read(joinpath(@__DIR__, "cost.jl"), String)
    Base.include_string(@__MODULE__, first(split(source, "# Isolated-process")), "wave.jl")
end
using Serialization
@assert realpath(pathof(HybridPlasmaPIC)) == realpath("src/HybridPlasmaPIC.jl")
@show pathof(HybridPlasmaPIC)
function capture_step(st)
    result = CUDA.@profile external = false step!(st)
    counts = Dict{Tuple{String,Int},Int}()
    for i in eachindex(result.device.name)
        name = strip(result.device.name[i])
        startswith(name, "[copy ") || continue
        occursin("device to device", name) && continue
        key = (String(name), Int(result.device.size[i]))
        counts[key] = get(counts, key, 0) + 1
    end
    @test !isempty(counts)
    @test all(k -> last(k) <= 24, keys(counts))
    bytes = sum(last(k) * n for (k, n) in counts)
    println((; copies = sort!(collect(counts); by = first), bytes))
    flush(stdout)
end
function run_case(i, n, T, mode, dir)
    println((; n, T, mode))
    st = init!(wave(n, T))
    step!(st)
    capture_step(st)
    files = ((save_checkpoint, load_checkpoint!, "raw"), (archive_run, load_archive!, "archive"))
    snap = cuda_hybrid_host_snapshot
    for stage = 0:2
        y = init!(wave(n, T))
        for _ = 1:stage
            step!(y)
        end
        for (write!, restore!, kind) in files
            path = joinpath(dir, "$i-$stage-$kind")
            if mode == "write"
                kind == "raw" ? write!(path, y) : write!(path, y; rng_seed = 9)
                serialize(path * ".saved", snap(y))
            else
                before = snap(st)
                outcome = try
                    restore!(st, path)
                    "continued"
                catch err
                    err isa ArgumentError || rethrow()
                    @test isequal(snap(st), before)
                    sprint(showerror, err)
                end
                mode == "check" && @test outcome == "continued"
                if outcome == "continued"
                    expected = deserialize(path * ".saved")
                    @test isequal(snap(st), expected)
                    if mode == "check"
                        tmp = joinpath(dir, "second-$i-$stage-$kind")
                        save_checkpoint(tmp, st)
                        other = init!(wave(n, T))
                        load_checkpoint!(other, tmp)
                        @test isequal(snap(other), expected)
                        @test step!(other) === other
                        if stage < 2
                            prior = joinpath(dir, "$i-$(stage+1)-$kind.saved")
                            @test isequal(snap(other), deserialize(prior))
                        end
                        @test step!(st) === st
                        @test isequal(snap(other), snap(st))
                        init!(st)
                        @test snap(st).configuration.fourier === :derivative_null_v1
                    else
                        @test step!(st) === st
                    end
                end
                println((; i, stage, kind, outcome))
                flush(stdout)
            end
        end
    end
end
@testset "Physical transfers and checkpoint continuation" begin
    mode, dir = ARGS
    @assert mode in ("write", "read", "check")
    for (i, (n, T)) in enumerate((((257,), Float64), ((53, 7), Float32), ((127, 32), Float32)))
        run_case(i, n, T, mode, dir)
    end
end
