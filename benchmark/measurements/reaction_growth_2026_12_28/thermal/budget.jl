using HybridPlasmaPIC, Random, FFTW, LinearAlgebra, Test, Serialization
const H = HybridPlasmaPIC
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@assert Threads.nthreads() == 1 == BLAS.get_num_threads() == FFTW.get_num_threads()
@assert VERSION == v"1.13.5" && startswith(pathof(H), pwd())
@show VERSION Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(H)
const plan = first(ARGS)
const out = last(ARGS)
const models = (:warm_gas, :warm_cells, :moving_warm_cells, :elastic_gas)
const dir = mkpath(joinpath(out, plan))
const parent = joinpath(out, "control")
file = abspath("benchmark/ionizing_electrostatic.jl")
code = first(split(read(file, String), "if length(ARGS) == 2"))
code = replace(
    code,
    "include(\"source_restart.jl\")" =>
        "include(" * repr(abspath("benchmark/source_restart.jl")) * ")",
)
code = replace(
    code,
    "cost(sample) = (ms = 1e3 * sample.time, bytes = sample.bytes)" => "cost(sample) = (ms = 1e3 * sample.time, bytes = sample.bytes, gc_ms = 1e3 * sample.gctime)",
)
Base.include_string(Main, code, file)
function archived(name, directory)
    stem = joinpath(directory, string(name))
    simulation = build(name)
    load_checkpoint!(simulation..., stem)
    path = stem * ".archive"
    write_sample = @timed archive_run(path, simulation...; rng_seed = 2)
    test = build(name)
    load_archive!(test..., path)
    test = build(name)
    load_sample = @timed load_archive!(test..., path)
    println((;
        name,
        archive_write = cost(write_sample),
        archive_read = cost(load_sample),
        file_bytes = filesize(path),
        peak_bytes = Sys.maxrss(),
    ))
    flush(stdout)
    return nothing
end
if plan == "repeat"
    @testset "Both sources on current reader" begin
        for name in models
            replay(name, parent)
            replay(name, joinpath(out, "candidate"))
            @test true
        end
    end
else
    @testset "Matched warm source workloads" begin
        for name in models
            measure(name, dir)
            archived(name, dir)
            replay(name, dir)
            if plan == "candidate"
                for suffix in ("", ".next", ".diagnostics")
                    state = string(name) * suffix
                    @test same(
                        deserialize(joinpath(dir, state)),
                        deserialize(joinpath(parent, state)),
                    )
                end
            end
            @test true
        end
    end
end
@show Sys.maxrss()
