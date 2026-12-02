"""
Kinetic diagnostics for *Surface-Wave Sensitivity to Velocity Correlations*: native
calculations from `TPSSurface.MatchedFamily`, not time-stepping the hybrid PIC model.
Units: v₀, ωₚ, v₀/ωₚ. A surface pole uses exp(+iωt); Im ω > 0 means damping.
"""
module TPSSurfaceWaves

import ..TPSSurface as ES
using ..TPSSurface: MatchedFamily

include("tps_surface_waves/equilibrium.jl")

end # module
