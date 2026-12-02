"""
Source-driven P3 Fourier–Vlasov verification in v₀ and plasma-time units. Positive
modes here multiply exp(+imK(x-wf*t)); conjugate them for manuscript coefficients.
This is a local ambient kinetic model with a linear, prescribed energetic beam.
"""
module TPSNonlinear

using LinearAlgebra
using ..TPSOnset: ReflectedBeam, LegendreRule, speed_ratio, clipped_energy, REST_ENERGY

include("tps_nonlinear/source.jl")
include("tps_nonlinear/radau.jl")
include("tps_nonlinear/diagnostics.jl")

end # module
