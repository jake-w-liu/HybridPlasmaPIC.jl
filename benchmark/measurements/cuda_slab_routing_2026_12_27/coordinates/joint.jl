include("base.jl")
module SlabKernels
include(joinpath(pwd(), "test", "device", "cuda_slab_kernels.jl"))
end
@assert !MPI.Initialized()
module SlabSources
include(joinpath(pwd(), "test", "device", "cuda_slab_source_kernels.jl"))
end
@assert !MPI.Initialized()
include("stress.jl")
include("stock_cost.jl")
finish()
