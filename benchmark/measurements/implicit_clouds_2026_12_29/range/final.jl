using Test, HybridPlasmaPIC, LinearAlgebra, FFTW
import MPI, PencilArrays, PencilFFTs
@assert !MPI.Initialized() && VERSION ≥ v"1.13"
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
include(joinpath(pwd(), "test", "support", "TestSupport.jl"))
module EdgeCases
include("edgefix.jl")
end
module ShapeCases
include(joinpath(pwd(), "test", "models", "implicit_em_shapes.jl"))
end
module Analytic
include("wave.jl")
end
module LocalPencil
include("auditfix.jl")
end
@assert !MPI.Initialized()
println("finish peak ", Sys.maxrss())
module Guard
include("guardfuzz.jl")
end
