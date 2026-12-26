# Annulus heating acceptance study

The numerical parent is 55fac640b70017e3cb1cf44783c11b5878999cb1 on the
Windows workstation. Julia 1.13.5 uses one thread and one OpenBLAS thread.
The developed project resolves SpectralOperators 0.1.10, FFTW 1.10.0 and
MPI 0.20.29. The initial tests have no random draws. The following limits were set
before evaluating the new tests.

## Checks

1. Replay the same accepted electron or ion map and every launch share
   exactly from a legacy trace even if current arithmetic rejects that trace.
   A fresh step must use current arithmetic. Mixed maps fail. Zero-duration
   calls and any rejected load, step or save must leave the whole visible
   and saved state unchanged.
2. Use a separate SI ray solver with a pole-cleared determinant, numerical
   derivatives, transverse axes aligned to the wavevector and fixed RK4
   quadrature. Check both species at the original settings and with each
   temperature doubled separately. Compare 8192 and 16384 intervals over
   0.008, asking for absolute agreement within 2e-8 for both absorption
   fractions, a tenth of the existing finest tolerance. Compare to the
   published seven-digit controls and require the adaptive solver at 1e-9
   to agree within 2e-7. Test the held-out velocity-space response through
   both ion and electron receivers. Keep the coupled first-order envelope
   [0.7, 1.3] for the errors in absorbed energy and in the heated field
   or particle velocities for 2, 4, 8 and 16 steps.
3. For the live first interval refine the annulus with 4, 8 and 16 radial
   cells, 2M+1 poloidal nodes and three sectors. Use an orbit-resolved
   source over 0.008 at 1e-9. Compare total absorption including the
   outside share to the independent continuum result. With cold quiet
   loads CIC assigns cell-centre weights and averages the volume
   Jacobian at adjacent centres. On the sampled interior shell the
   resulting density bias is second order. Require decreasing errors and
   order 1.5 to 2.5. The evolving source in later intervals is tested
   separately because a single ray is a spatially singular source.
   Repeat at fixed mesh with 1, 2, 4, 8 radial markers per cell using
   second-order composite midpoint loading. Require decreasing successive
   differences and order 1.5 to 2.5. The term in the density Jacobian
   that varies quadratically in radius has a nonzero midpoint error.
4. In a full, self-consistently evolving trajectory refine the ray
   alone through tolerances 1e-6, 1e-7, 1e-8 and 1e-9. For every accepted
   opening sample, compare total absorption to an independent trace.
   Keep the original 1e-5, 2e-7 limits at ordinary and finest tolerances.
   Observe response outside the energy ledger through pressure, velocity
   and field changes. Across all trials require exact energy accounting,
   exact launch partition, positive transfers and conserved ion charge.
5. Use the full original electron feedback setup over 128 steps of 1/8192
   (four times the original physical interval) with samples every 32.
   Record warmed setup, evolution, diagnostic, raw and archive save and
   restore time and bytes, file size, and process high-water memory.
   No optimization claim. Compare three parent/candidate pairs with
   alternating order. Keep the existing 1.5 screen for ratios of medians
   and medians of paired ratios. Check retained checkpoint size and
   allocated bytes per block at the same limit relative to the first
   block, and all saved fields and continuation exactly across processes.
   The workstation is shared. Any screen failure or inability to reserve
   an exclusive window stays visible.

## Response controls before the coupled runs

Start the mesh and loading checks with uniform electron pressure and
the vacuum field. At a step of 1/16384 the leading pressure increment
is h(γ−1) times the measured power density. The source generates an
ion force during the step. Require relative error below 0.001 in the
pressure increment and 0.0001 in integrated electron heat. This allows
the compressional response on the finest grid, with radial spacing
about 0.18 ion lengths. Compute the physical volume independently and
check integrated charge to 1e-12 relative. For the live ion test use
the same two opposing quiet beams per toroidal cell as the regression
tests, two radial samples, one species, power 512 and end time 1/256.

## Radial crossing check

The first run found nonmonotone changes in work deposited inside
the annulus when refining the ray. Keep the original tests. To measure
the effect, now locate both crossings of the inner radius by bisection
in the separate SI solver. Request 2e-8 absolute agreement of the two
fixed grids in both mapped species fractions. At each electron launch
the difference between the mapped measurement and the independent
integral must lie within the sum of the power of segments crossing
the inner radius plus the total absorption tolerance. Require that
the width of this interval shrink from tolerance 1e-6 to 1e-9 at the
same initial state. Record every intermediate result. These limits
measure the midpoint discretization, whose local classification can
switch either way when the adaptive step changes.

## Additional marker noise and method controls

After the deterministic runs, add an independent random experiment on
the 2 × 5 × 3 cell grid. Keep the cell charge and the two angular
midpoints fixed. Split each cell's marker into 1, 4 and 16 equal parts
and jitter each radius independently by up to 1/8 of a cell. Use
Xoshiro seed 630000 + 100 P + k for P markers per cell and replicates
k = 1 to 24. Take one coupled step of 1/16384 with ray tolerance 10⁻⁹.

For linear radial CIC the density change is a sum of independent
uniform offsets. Require reconstruction of each opening density to
10⁻¹² relative by independent volume integration of the stipulated
surface weights. Predict the RMS of the total electron share about
its quiet value using the SI slope at that density with a central
relative perturbation of 10⁻⁵ at constant pressure. At all levels
require both RMS values to be between 0.5 and 1.5 times the predictions.
Require falling RMS and endpoint order 0.25 to 0.75 against P. A
near-Gaussian RMS over 24 replicates has relative standard error
about 0.14. Report the estimated error from the scatter in squared
deviations. This study measures radial jitter alone.

For three independent challenges reverse the circular polarization
sign, omit the Landau square or halve the absorption rate in the
separate SI solver. Each should miss the nominal production electron
share by more than the same 2 × 10⁻⁷ limit as the unmodified solver.

## Live ion history

Repeat the long-trajectory checks and cost screens in item 5 for
the live ion launch after adding the accepted receipt check. Use the
opposed beams and 120 markers of the shorter time study. Resolve the
same 128 steps, including a full 32-step continuation in both formats
in a fresh process. Require both ideal released energy and pending grid
energy to close the in-mesh share exactly. Compare the complete stored
state of all three parent and three candidate runs. Keep all three
alternating-order time and allocation pairs.
