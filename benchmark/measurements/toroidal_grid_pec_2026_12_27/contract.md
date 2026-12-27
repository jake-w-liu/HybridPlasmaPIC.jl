# PEC current study on the circular torus

The frozen parent for the local comparison is `5cd17e8a` on the Windows
NVIDIA workstation, Julia 1.13.5, one CPU thread and one OpenBLAS thread.
The parent source hashes and the original study, conducting wall witness and
exploratory transfer trials are retained with this record. No GPU is used.

## Method and tests fixed before integration

- Keep the same grid, signed curl, Hodge star, volume, angular transfer,
  axis, CIC, Hall, RK4 and PEC trace. Use one radial transfer and its
  transpose for the electric line integrals and total current. The
  proposed correction is −PᵀDW/4, with the centered second difference D,
  the odd PEC ghost, linear dual-current interpolation P, extrapolation
  at the outermost centre and cubic taper W in enclosed volume. The
  model guide derives the coefficients. Several other stencils were
  screened during development on the original manufactured and live
  cases. Those cases are development checks.
- Preserve every gate in `benchmark/toroidal_grid_hybrid.jl`, including
  both 1.6 interior-current and induction orders. Also require each
  all-cell current order there to exceed 1.6. Retain absolute errors.
  Keep the old half-order witness on the parent.
- Hold out a toroidal field mode from a poloidal potential and a second
  toroidal harmonic from a toroidal potential, both with a double zero
  in the radial envelope of the potential. Test the volume-weighted
  all-cell and wall-ring RMS current errors against analytic curls.
  Expect second order and screen at 1.6 per doubling for n = 8, 16, 32
  in Float64 and 8, 16 in Float32. Compare further axial velocity
  profiles at two small integration intervals and retain their errors.
- A missing correction, an incorrect transpose and a change of sign in
  the PEC ghost must be detected by the manufactured-current, independent
  work and radial-coefficient checks. Include the minimum grid and
  Float32. Preserve the existing rejection and RK4 tests.
- Validate the exact stored step of schema 1 with the historical transfer.
  Keep its history through a save before advancing. Advance with the
  corrected fields, publish schema 2 at the successful step and check both
  raw and archive continuation in fresh processes. A corrupt opening,
  schema or phase must fail before publication.
- Repeat the original five warm n = 8 trials for complete setup, step,
  diagnostics, raw and archive save and restore. Keep the 1.5× time
  regression screen on medians, allow at most 1% additional allocation
  for O(n) radial stencils and stay below the 4 GiB process limit. These
  are local checks on shared hardware. Distributed and device tests,
  matched-error throughput and long-time balance remain open.

## Correction from the pre-validation derivation

The unscaled first integration passed the original development gates.
Before running the additional modes, expansion at the outermost centre
showed that the φ area share `1/2 + δ`, with `δ = 1/(8(n-1))`, leaves
a first-order term there. Multiply the φ correction by `1 - 2δ` to
recover the missing fraction. Keep the θ weight and all gates unchanged.

## Decision after the linear extrapolation trial

The extra Aφ mode missed the 1.6 wall gate on the first doubling, and
the induction error with a linear zero at the wall was 16.48% at n = 16.
Applying D to a product with the taper differentiates the taper as well
as the field. Screen corrections with W outside the difference. Preserve
the two orders for each doubling, use both components in K and Kᵀ, and
retain all errors. These additional profiles now belong to development.

The independent check on the selected method combines the poloidal
potential with amplitude −0.35 and the toroidal potential with amplitude
0.6 in harmonic 3. Use R₀ = 2.75, a = 1, μ = 1.3 and meshes n × (3n + 1)
× (5n − 1) at n = 8, 16 and 32 in Float64. Require volume-weighted
magnetic, total current and wall-ring current RMS orders above 1.6 on
both doublings. No boundary cells are omitted from the total.
