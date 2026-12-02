"""Local prescribed-current, open-box 3V preparation (time in collision units, v in v₀)."""
module TPSPrepare

using LinearAlgebra: Symmetric, cholesky
using SHA: sha256
using Random: Xoshiro, randperm!, randn!, randexp

include("tps_prepare/heat.jl")
include("tps_prepare/state.jl")
include("tps_prepare/evolve.jl")

end # module TPSPrepare
