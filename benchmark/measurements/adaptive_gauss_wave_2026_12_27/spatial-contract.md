# Supplementary spatial diagnostic

Keep every predeclared transmission and stationary gate. This separate
calculation examines the semidiscrete residual before time advancement.
Use the same initial incident cochains, both propagation directions and
h = 1/n on n = 4, 8, 16, 32 roots in x. Compare a half-refined slab
with an unrefined periodic control. Use c = 1 and unit permittivity and
permeability. This calculation uses no fitted constants and no candidate
integration code.

For Ey = cos(2π(x − x₀ − st)), Bz = s Ey with x₀ = 1/2 − s/32,
take analytic time derivatives at t=0. Compute R_E = H_E⁻¹ Cᵀ H_B b − e'
and R_B = −C e − b'. Use Hodge norms relative to the analytic derivative
and maximum intensive component errors. Record the exact energy fraction
of R_E in leaves touching x = 0, 1/2 or 1. Also inspect the charges
of the initial interpolant and its analytic derivative. Do not change
the initial field to force agreement.

Faraday integrates the analytic wave exactly by Stokes. Uniform-grid
Ampère uses a face average and a centered difference, each introducing a
factor sinc(h), so R_E = (sinc(h)² − 1) e' on the uniform grid. Require
the intensive discrepancy from these analytic identities to stay below
128 n eps(Float64), covering cancellation of rounded field values in
the spatial differences divided by h or h/2. Require the summed leaf
squares to equal the full squared norm exactly. The adaptive Ampère
residual is a diagnostic, not a replacement convergence gate. A local
strong residual need not give the same order as the solution error.
