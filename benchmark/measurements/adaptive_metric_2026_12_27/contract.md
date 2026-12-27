# Slab metric controls

These controls were added in stages. The [earlier Gauss-wave contract](../adaptive_gauss_wave_2026_12_27/contract.md)
remains in force, including the two propagation directions, raw and
charge-compatible families, two time splits, single-rate and uniform-fine
controls, all error ratios and every failure. Run each job on Julia 1.13.5,
with one CPU thread and one BLAS thread. Exclude other backends.

## Before the first metric experiment

At `0e1c7e65`, inspect the two scalar Hodge forms independently.
Use exact arithmetic on slabs of four or eight roots in the normal
direction, two along each tangent, and one complete refined half.
Use all permutations of the propagation axis and the electric axis,
root widths (1,1,1) and (1,2,3), both choices of the refined half,
and both the interior and seam interfaces. Put the origin on the
interface. Stencils under test must miss the periodic cut of the
affine polynomials.

For normal x, electric y and magnetic z, integrate Ey = x and Bz = x.
Require all of the following before proposing a change.

- The magnetic divergence vanishes and Stokes gives curl(E)z = 1.
- Each local volume mean from the consistency rows equals the analytic
  mean on the adjacent cells, in all directions.
- The nodal displacement divergence of Ey vanishes.
- The weak magnetic load is exactly the electric mass applied to −ŷ.
  Reverse this sign under an odd axis permutation.

The standard metric promises consistency on constants. A failure of
these additional controls identifies a spatial approximation error.
Check a symmetric split-face rule with the same positive diagonal,
magnetic form and incidence. A new mass form needs its own persistence
policy. Preserve the refined-corner cavity bounds.

## After the symmetric rows alone failed the wave ratios

For Bz = x²/2, require the load for Ey′ = −x exactly. Integrate the
quadratic over each magnetic face, including its second central moment.
In terms of the cell width h and positive residual scale α the endpoint
electric matrix has diagonal h(1+α)/4 and off-diagonal h(1−α)/4.
The two-cell identity requires (3α−1)h² to be constant. First take
that constant to be twice the square of the finest spacing and use
the diagonal matching the electric row on each slab.

The leading squared-frequency error coefficient of this electric
form for an axial mode is (3α−2)h². It reverses sign on coarse cells.
For a second control, constrain the coefficient to the interval from
the finest to coarsest squared spacing on every leaf. This requires
(3α−1)h² = H² + hₘ², with H and hₘ the two extreme spacings.
Check the original oblique cavity bounds independently.

## After both electric-only variants failed the cavity bounds

Apply the same residual scale to the magnetic form. A transverse slab
wave has constant magnetic values on a leaf in the component-normal
direction, so this change should leave the axial calculation unchanged.
For an oblique cavity mode with electric field along z, the magnetic
correction subtracts the cross term in the leading electric dispersion
error. Check the same cavity bounds and require a refinement ratio above
3.5 for the frequency defect. Repeat the exact polynomial and complete
wave screens. Preserve positive energy, the CFL comparison, field work
and all charge controls. Keep a separate raw and archive continuation
test with strict rejection of earlier policies.
