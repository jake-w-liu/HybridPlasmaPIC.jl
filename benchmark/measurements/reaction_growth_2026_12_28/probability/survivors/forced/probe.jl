using HybridPlasmaPIC, Random, Serialization, FFTW, LinearAlgebra, Test
FFTW.set_num_threads(1)
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads()
include(joinpath(pwd(), "benchmark/source_restart.jl"))
include(joinpath(pwd(), "test/integrators/support/ionizing.jl"))
function model(T, family, flat, rate, v)
    g = FourierGrid((4,), (one(T),))
    ps = together(g, spread(length(v)); speed = 0)
    ps[1].v[2] .= v
    opts = if family == :cold
        (;)
    elseif family == :moving
        (neutral_velocity = (zero(T), T(1 / 4), zero(T)),)
    else
        v1 = (zero(T), T(1 / 4), zero(T))
        v2 = (zero(T), T(-1 / 4), zero(T))
        (neutral_streams = ((fraction = 1, velocity = v1), (fraction = 1, velocity = v2)),)
    end
    cross_section = flat ? table((0, 4), (rate, rate)) : rate
    run = started(g, ps; neutral_inventory = 8, cross_section, E_iz = 1 / 8, opts...)
    step!(run..., T(1 / 16))
    return run
end
function runprobe(T, family, flat, failure, loader, filename)
    proper = model(T, family, flat, CERTAIN, [2, 2])
    prior =
        failure == :none ? model(T, family, flat, 0, [2, 2]) :
        model(T, family, flat, CERTAIN, [0, 2])
    snapshot = deepcopy(H._checkpoint_state(proper...))
    data = deepcopy(H._checkpoint_state(prior...))
    @assert snapshot.last.events == 2 && data.last.events == (failure == :none ? 0 : 1)
    changed = (; data..., cross_section = snapshot.cross_section)
    if failure == :one
        changed.inner.species[1].v[2][1] = 2
    end
    if loader === load_checkpoint!
        serialize(filename, changed)
    else
        archive_run(filename, prior...; rng_seed = 3)
        H.save_run(filename, changed, H.load_run(filename).meta)
    end
    result = try
        loader(proper..., filename)
        "ACCEPTED"
    catch e
        sprint(showerror, e)
    end
    unchanged = same(snapshot, H._checkpoint_state(proper...))
    println((; T, family, flat, failure, loader, result, unchanged))
    flush(stdout)
    if "check" in ARGS
        @test occursin("escape ionization", result)
        @test unchanged
    else
        @test result == "ACCEPTED"
        @test !unchanged
    end
end
@testset "Cold and tabulated targets" begin
    mktempdir() do d
        for T in (Float32, Float64),
            family in (:cold, :moving, :streams),
            flat in (false, true),
            failure in (:none, :one),
            loader in (load_checkpoint!, load_archive!)

            runprobe(T, family, flat, failure, loader, joinpath(d, "file"))
        end
    end
end
@show Sys.maxrss()
