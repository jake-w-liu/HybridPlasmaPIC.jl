# Physical-volume particle weights on the circular torus

## Local contract before changing the solver

The baseline is c1b7edc5b9d48355bc52a132ed69455776029fe4. Use the same
Julia 1.13 CPU environment, one Julia and one BLAS thread on both sides.
Freeze the baseline source and environment separately. This study concerns
the serial grid and cold Hall model in M035 and M036. The original
crosswalk maps them to P19. The wider P20 package and M037 remain separate.

For a uniform physical population, the integral of a particle weight against
r (R₀ + r cos θ) must be the measured cell volume. For the uncorrected first
ring, integrating over the angles leaves 1/8 + 5/12 = 13/24 in units
of Δr². The ring measure is 1/2. Doubling the mesh cannot remove that
8⅓% excess. Total charge and the usual work tests cannot detect it.

- Correct each interval between adjacent centres with the same positive
  weights in deposition and Cartesian gather. Use a poloidal midpoint split
  with the exact angular measure, a first-ring mixture with the local angular
  mass fractions and a quadratic correction in radius for each angular cell.
  Keep the exact nodal values, compact support outside the axis region,
  axis limit, wall clamp, periodic angles and the PEC field operator.
- Compare cell density and constant-velocity current to one on coarse
  odd/even grids using independent composite Gauss quadrature of the
  physical volume. Include a nearly closed central hole. Require maximum
  error below 512 eps(T) in both precisions. Detect the uncorrected radial
  split, plain linear angular interpolation and a uniform ring away from
  the axis. Check weighted virtual work for nonuniform ions, including
  points in the mixed region. Retain the original smooth RK4, manufactured
  field and induction gates, including 1.6 for both all-cell current orders.
- Separate finite sampling from mesh error. Use 16 independent realizations
  of importance sampling with 512, 2048, 8192 and 32768 ions at fixed
  resolution. Use initial density and the electric field after a live step
  as distinct observables. Expect inverse square-root RMS scaling. Screen
  the endpoint exponent over this 64-fold range in [0.4,0.6] and report
  intermediate values and seed spread. The reference for the short live
  step is deterministic quadrature. It has a finite quadrature error.
- Compare a meridional tracer to the independent gyroangle integral in
  Bφ = B₀R₀/R at n = 4, 8, 16. Expect second order away from the axis,
  first order locally in the axis and wall layers. Screen both endpoint
  position and velocity at order above one over both doublings. Check
  kinetic speed and axial canonical momentum. Distinguish a tracer check
  from the existing fully coupled induction and RK4 studies.
- Check rejection, no publication on failure, schema 1 and 2 replay and
  migration. Old steps must replay with their own methods. Re-saving before
  a new step keeps their replay law. Fresh diagnostics and advances use
  the revised weights. Raw and archive records must continue identically
  across processes under the same implementation and environment.
- Retain the previous PEC resource screens on the same five warm n = 8
  samples for setup, step, diagnostics and both save and restore formats.
  Compare medians with the frozen parent. Flag time above 1.5×, allocated
  bytes above 1.01× or a 4 GiB process peak. Measure metric setup,
  mapping, deposition and gather separately. Compare the same physical
  load and error criteria. If the baseline fails the density criterion,
  no speedup at matched density error can be inferred.

These are local qualification checks. Production claims, exact-revision CI,
external scientific validation and independent release review require
separate evidence.

## First correction and further test fixed before integration

Correcting the cell integrals alone passed the density and noise screens
but the tracer position error fell by only 0.77 order at the first
doubling. The quadratic radial correction shifts a linear Cartesian field
by order Δr in the innermost intervals. Distributing a share to two
opposing angular neighbours on the receiving outer ring removes the
leading shift. Choose the smallest symmetric angular separation at least
π/(2b) at radial face b. This gives a positivity bound while keeping the
physical displacement of order a cell width. Normalize each share by the
integral of the local quadratic cloud against the radial measure, so each
angular exchange has the same integrated mass. Preserve all original
screens. Retain the errors on the original tracer as development data.

Hold out an inward moving tracer with signed speed −0.475 at R = R₀ + 0.27,
gyroangle 0.85, n × (4n + 1) × (4n − 1) and the same other inputs and
criteria. This tests odd angular grids, an inward trajectory and a second
range of phases.

## Component cost follow-up

Five samples with 8,192 randomly located ions gave 0.623 ms per deposition
on the original method and 1.355 ms with the symmetric angular exchange.
Complete step time on the original study rose by 12% and passed the
original gate. Keep all weights and accepted values unchanged. Test
combining the underflow probes by the smallest nonzero velocity factor
and checking for overflow once per cell after accumulation. Compare the
same random load with the same five samples. Aim to bring the measured
scatter within 1.5× the original time with unchanged allocation and
preserve all complete-operation gates. Check the equivalent small-product
predicate independently across the exponent range, including zeros.

## Independent finite-time control fixed before assembly

Linearize the interacting cold model at the exact current-free Bφ seed,
with four positive off-grid ions on a 3 × 4 × 5 mesh. Include the mixed
axis region, both interior radial intervals, a clamped outer point and
both angular seams. Assemble oriented face incidence, edge chords, Hodge
and mass weights, particle shape and the full linearized evolution matrix
independently. Use its matrix exponential at twice the inverse maximum
angular frequency. Require nonzero magnetic response and compare the
centred difference of two fully nonlinear runs at velocity amplitudes
±2⁻¹⁴. Use 2, 4 and 8 steps. Screen the relative errors of flux, ion
velocity and displacement at order above 3 over each doubling with each
last error below 0.0003. Check the weighted skew identity independently
of the timestep. At finite amplitude 0.01, also track perturbation energy
for eight periods of the highest linear frequency at 64 steps per period.
Require peak relative drift below 0.001. This is a finite-time discrete
wave and stability check, without an infinite-time stability claim.
