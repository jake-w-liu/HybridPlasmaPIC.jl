using LinearAlgebra
@assert length(ARGS) == 2 && last(ARGS) == "delayed"
@show VERSION Threads.nthreads() BLAS.get_num_threads()
module Regional
include("regional.jl")
end
include("../births.jl")
module RepresentedRates
include("rates.jl")
end
