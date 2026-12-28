# Compare both historical CUDA releases and replay the old records
# using the CUDA release of the writer. This runs outside MPI.
using HybridPlasmaPIC, Test, Serialization
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical NVIDIA device required")
CUDA.allowscalar(false)
include(joinpath(pwd(), "benchmark/support/cuda_calls.jl"))
function destination(n, mode)
    p = ParticleSet{1,Float64}(0; q = -1, m = 1)
    extra = mode == :wave ? (;) : (; response_frequency = 1.0, atol = 1e-14, rtol = 1e-13)
    return cuda_implicit_yee_em_stepper(
        (n,),
        (Float64(n),),
        device(p);
        dt = 1 / 8,
        c = 2.0,
        background_charge = 1.0,
        extra...,
    )
end
function same(st, expected)
    snap = cuda_implicit_yee_em_host_snapshot(st)
    return isequal(merge(snap, (; runtime = nothing)), expected)
end
function compare(first, second, n, ppc, mode)
    file = joinpath(first, "$n-$ppc-$mode")
    other = joinpath(second, basename(file))
    for ending in (".state", ".next")
        a, b = deserialize(file * ending), deserialize(other * ending)
        @test keys(a.latest) == keys(b.latest)
        @test !haskey(a.latest, :work_reduction)
        # Compare every bit outside the five rational work totals.
        @test isequal(a, merge(b, (; latest = merge(b.latest, (; work = a.latest.work)))))
        differs = findall(!iszero, collect(a.latest.work .- b.latest.work))
        println((; n, ppc, mode, a.step, differs, delta = Float64.(a.latest.work .- b.latest.work)))
    end
    for (reader, path) in ((load_checkpoint!, file), (load_archive!, file * ".arc"))
        st = destination(n, mode)
        @test same(reader(st, path), deserialize(file * ".state"))
        @test same(step!(st), deserialize(file * ".next"))
        mktempdir() do d
            save_checkpoint(joinpath(d, "legacy"), st)
            @test same(
                load_checkpoint!(destination(n, mode), joinpath(d, "legacy")),
                deserialize(file * ".next"),
            )
        end
    end
end
println((; VERSION, cuda = pkgversion(CUDA), device = CUDA.name(CUDA.device())))
@testset "Exact legacy continuation with the original runtime" begin
    for (n, ppc, mode) in
        ((8, 1, :rest), (256, 1, :wave), (4096, 1, :wave), (4096, 16, :oscillator))
        compare(ARGS[1], ARGS[2], n, ppc, mode)
    end
end
