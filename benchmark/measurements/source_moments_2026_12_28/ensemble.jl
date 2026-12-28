using HybridPlasmaPIC, LinearAlgebra, Random, Test, FFTW
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@assert Threads.nthreads() == 4 && FFTW.get_num_threads() == BLAS.get_num_threads() == 1
@show VERSION Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads()
include("moment-oracle.jl")
include("plasma.jl")

function sample(h, pattern, offset, count, parallel)
    y = Array{Float64}(undef, 5, length(TIMES), count)
    if parallel
        Threads.@threads :static for k = 1:count
            y[:, :, k] .= history(1024, h, pattern, offset + k)
        end
    else
        for k = 1:count
            y[:, :, k] .= history(1024, h, pattern, offset + k)
        end
    end
    return y
end
