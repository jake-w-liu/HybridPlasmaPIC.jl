using LinearAlgebra, FFTW, Test
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@assert VERSION == v"1.13.5"
@assert Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
println((;
    VERSION,
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
    fftw = FFTW.get_num_threads(),
    cmd = Base.julia_cmd(),
))
flush(stdout)
@testset "Case 50 with periodic image correction and tensor weight reuse" begin
    include(joinpath(pwd(), "validation", "test", "coupled_error_control.jl"))
end
println((; peak = Sys.maxrss()))
