"""Local prescribed-current, open-box 3V preparation (time in collision units, v in v₀)."""
module TPSPrepare

using LinearAlgebra: Symmetric, cholesky
using Random: AbstractRNG, Xoshiro, randperm!

include("tps_prepare/heat.jl")

end # module TPSPrepare
