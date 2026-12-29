using HybridPlasmaPIC, LinearAlgebra, Random, FFTW, Test
FFTW.set_num_threads(1)
@show VERSION Sys.CPU_NAME Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(
    HybridPlasmaPIC,
)
@assert startswith(pathof(HybridPlasmaPIC), pwd())
@assert Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
include(joinpath(pwd(), "validation", "49_reaction_statistics", "run.jl"))
function part(fn, settings, seed)
    trial = @timed fn(settings, seed)
    println((;
        fn,
        settings,
        seed,
        bytes = trial.bytes,
        seconds = trial.time,
        peak = Int(Sys.maxrss()),
    ))
    for row in trial.value
        println(row)
        @test isfinite(row[5]) && row[5] <= row[6]
    end
    flush(stdout)
end
@testset "Case 49, all three elastic parts" begin
    part(_elastic_rows, _REACTION_SETTING.beam, 90)
    part(_cooling_rows, _REACTION_SETTING.cooling, 40)
    part(_equilibrium_rows, _REACTION_SETTING.equilibrium, 30)
end
