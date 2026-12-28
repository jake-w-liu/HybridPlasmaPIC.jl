using LinearAlgebra, FFTW
LinearAlgebra.BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
ENV["HPIC_TEST_PROCESSES"] = "1"
@show VERSION Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads()
append!(
    ARGS,
    ["particles/collisions", "particles/ionization_bounds", "integrators/ionizing_electrostatic"],
)
include(joinpath(pwd(), "test", "runtests.jl"))
