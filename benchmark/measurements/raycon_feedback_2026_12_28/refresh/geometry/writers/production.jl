using HybridPlasmaPIC, LinearAlgebra, Test
@assert VERSION == v"1.13.5" && BLAS.get_num_threads() == Threads.nthreads() == 1
@assert !haskey(ENV, "PMI_RANK")
@show VERSION pkgdir(HybridPlasmaPIC) BLAS.get_num_threads() Threads.nthreads()
flush(stdout)
include(joinpath(pkgdir(HybridPlasmaPIC), "test", "runtests.jl"))
module Coupled
using HybridPlasmaPIC
include(joinpath(pkgdir(HybridPlasmaPIC), "benchmark", "raycon_history.jl"))
coupled_main()
@testset "A195 complete amplitude record" begin
    st = live(setup(), 8, 4; warm = true, deposition = :resolved)
    saved = deserialize(joinpath(@__DIR__, "old-8.raw"))
    heat = st.ion_rf_heating
    ray = heat.ray
    base = H._tah_rf_ray_problem(ray.problem)
    samples = H._tah_ion_rf_si_samples(heat, saved.ion_rf_phase.moments)
    electron = H._tah_rf_profile_correction(
        ray,
        base,
        ray.electron_species,
        [(n, te) for (n, _, te) in samples],
    )
    ion = H._tah_rf_profile_correction(
        ray,
        base,
        heat.ray_species,
        [(n, ti) for (n, ti, _) in samples],
    )
    prob = H.Raycon._with_flux_profiles(base, electron, ion)
    trace = H._tah_rf_run_trace(ray, prob)
    for i = 1:2
        @test agrees(trace, deserialize(joinpath(@__DIR__, "trace-$i.txt")))
    end
    @test only(trace.amplitude).status == :end_of_span
end
end
