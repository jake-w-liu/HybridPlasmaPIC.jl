# Two counterstreaming clouds at a dielectric interface

P27, M047. The solver is the serial Float64 adaptive composite electrostatic
model at `476d349ce28d0ce41d550a6f236d40eda27b916e`. The controls below
were set using only the independent strip equations before the first
two-cloud run. Keep the original [one-cloud benchmark](../../adaptive_dielectric_mode.jl)
and all its thresholds separate.

The unit square has periodic y, conducting plates at x = 0 and 1 held at
0 and 1/4, and relative permittivities 1 and 4 on either side of x = 1/2.
Each triangular cloud has half widths 1/4 and 1. The y images therefore
sum to one. Both clouds stay clear of the electrodes. The first and second
species have charges (1, −1), masses (1, 2), weights (3/4, 1/2), opening
x (7/16, 9/16), y (3/8, 5/8) and x velocities (1, −1). All other
velocities vanish. Both centers must cross the interface by time 1/8.

For N = 4, 8 and 16 compare a base N × 2 mesh with the entire right half
split in both dimensions to a uniform 2N × 4 mesh. Use 4, 8 and 16 equal
steps on every mesh, `rtol=1e-12` and the default iteration cap. Use all
steps, including the initial state. Store every position, velocity,
field energy and accumulated plate work. Keep the full final leaf mean
fields. The orbit norm is the maximum over sampled times of the Euclidean
error in both x positions and both x velocities.

## Independent limits

The Python reference will integrate Gauss's law at fixed voltage. Use
three-point Gauss quadrature on each polynomial piece, with breaks at
both centers, support boundaries and the dielectric jump. This rule
is exact through degree five. The field is piecewise quadratic, field
energy quartic and the cloud force integrand cubic. Project the field
onto each strip average for the semidiscrete force. The resulting
piecewise linear potential satisfies the two-dimensional weak equations,
including the hanging constraints, since the exact potential depends
only on x and x derivatives of Q1 tests are independent of x in a leaf.

* Check the projected kick–drift–kick orbit, each field energy and signed
  plate work within 1e−10. Check final leaf mean fields within 1e−9,
  transverse motion within 1e−10, exact charge and accounting, and the
  solver's original weak Gauss tolerance.
* Refine time at fixed mesh against independently integrated RK4 at
  256 and 512 steps. Their orbit difference must be below 1e−9. Both
  measured time orders must lie between 1.8 and 2.2.
* At 16 equal steps, compare each mesh with continuous space at the same
  kick times. Require both spatial orders of orbit and final field energy
  between 1.75 and 2.25, and the same orders for the graded versus uniform
  orbit discrepancy. Each finest orbit must also be within 1e−4 of the
  continuum RK4 trajectory. Require the continuum RK4 refinement difference
  below 1e−9 and its total energy change minus plate work below 1e−10.
* Reversing the plate voltage, setting both marker weights to one, or
  interchanging the two permittivities must each miss the finest graded
  trajectory by more than 1e−3. Apply these controls one at a time.
* At N = 8 and 16 steps save halfway through each mesh type. Both raw
  and archive continuations in a fresh process must exactly reproduce
  the saved and closing states and their diagnostics.

Run on one Julia and one BLAS thread. Retain timings, allocated bytes and
process high-water memory for initialization, stepping, diagnostics, save
and restore. Screen each Julia process against 600 seconds and 4 GiB RSS.
There is no random loading or stochastic uncertainty in this problem.
This campaign does not test dynamic regridding, transverse structure,
magnetic fields or a hardware backend.
