using HybridPlasmaPIC, Random, Serialization, FFTW, LinearAlgebra, Test
FFTW.set_num_threads(1)
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads()
include(joinpath(pwd(), "benchmark/source_restart.jl"))
include(joinpath(pwd(), "test/integrators/support/ionizing.jl"))

function two_births(T, sites, impulses)
    mesh = FourierGrid((4,), (one(T),))
    ps = together(mesh, [(x,) for x in sites]; speed = 0)
    ps[1].v[2] .= impulses
    run = started(mesh, ps; neutral_inventory = 8, cross_section = CERTAIN, E_iz = 1 / 8)
    step!(run..., T(1 / 16))
    @test run[1].last.events == 2
    return run
end

function trial(T, loader, file, check)
    a, b = 1 / 8, 3 / 8
    for (sites, incoming, stale) in (
        ((a, b, a), (5 / 8, 5 / 8, 0), 3),
        ((a, b, a), (0, 5 / 8, 5 / 8), 1),
        ((a, b, b, a), (5 / 8, 5 / 8, 0, 0), 4),
    )
        run = two_births(T, sites, incoming)
        original = deepcopy(H._checkpoint_state(run...))
        changed = deepcopy(original)
        changed.inner.species[1].v[2][stale] = one(T)
        if loader === load_checkpoint!
            serialize(file, changed)
        else
            archive_run(file, run...; rng_seed = 3)
            H.save_run(file, changed, H.load_run(file).meta)
        end
        result = try
            loader(run..., file)
            "ACCEPTED"
        catch err
            sprint(showerror, err)
        end
        unchanged = same(original, H._checkpoint_state(run...))
        println((; T, loader, sites, stale, result, unchanged))
        if check
            @test occursin("escape ionization", result)
            @test unchanged
        else
            @test result == "ACCEPTED"
            @test !unchanged
        end
    end
    for (sites, incoming) in
        (((a, a, b), (0, 2, 5 / 8)), ((a, a, a), (5 / 8, 0, 2)), ((a, a, a), (2, 0, 5 / 8)))
        run = two_births(T, sites, incoming)
        original = deepcopy(H._checkpoint_state(run...))
        if loader === load_checkpoint!
            save_checkpoint(file, run...)
        else
            archive_run(file, run...; rng_seed = 3)
        end
        loader(run..., file)
        @test same(original, H._checkpoint_state(run...))
    end
end

@testset "Ordered primary assignment with repeated sites" begin
    mktempdir() do d
        for T in (Float32, Float64), loader in (load_checkpoint!, load_archive!)
            trial(T, loader, joinpath(d, "collision"), "check" in ARGS)
        end
    end
end
