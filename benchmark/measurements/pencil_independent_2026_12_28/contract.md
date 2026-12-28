# Independent spatial samples of a charged standing wave

Use the same periodic box (1.5, 8, 2.5), odd mesh (3, 9, 5), light
speed 2 and transverse circular electric mode of amplitude A=1/8 as
the distributed implicit EM refinement. Zero magnetic field and all
velocities initially. Draw M electron positions independently in all
three directions and fix a positive marker at each initial electron
location. This cancels initial charge pointwise without suppressing
sampling of the mobile density. All charge magnitudes and masses are
one. Each weight is V/M with V the box volume.

The initial complex force on a resting electron is −A times a unit
phase times (1−a+a exp(2πi/9)), where a is the fractional y coordinate.
The exact initial kinetic curvature normalized by V A² is therefore

    R = mean[1 − 4a(1−a) sin²(π/9)].

Its uniform mean is 1 − 2 sin²(π/9)/3. The variance is
4 sin⁴(π/9)/(45 M). Draw 32 independent seeds 89101–89132 at each
M = 256, 1024, 4096 with nested samples and alternate polarizations.
Generate the same positions on every layout. Include the full Maxwell
and particle equations in each measured trial, including charge
correction. Do not freeze the field during the step.

Use the first step at h = 1/32, 1/64 and 1/128 on separate initial
states. Estimate R from 2 K(h)/(V A² h²). Midpoint acceleration
changes by O(h²), since the initial electric time derivative vanishes,
the first displacement is quadratic and the magnetic force is quadratic.
Test the mean absolute bias against the exact sample. Require both
orders between 1.8 and 2.2, and every finest error below 2e−4. Use
(4 R(h/2)−R(h))/3 at the two smallest h for the noise estimate,
requiring absolute error below 1e−5 on every draw. Require the mean
deviations and mean-square deviations about the analytic mean to
lie within 3.5 standard errors under the exact sampling law. For N=32
samples these errors are sqrt(var/N) and var sqrt((2−6/(7 M))/N).
The endpoint decay exponent of RMS versus particle count must be
0.3–0.7. Report its paired jackknife standard error across seeds.

For every trial require the nonlinear residuals at most 1e−11, Gauss,
continuity and magnetic divergence at most 256 eps(Float64), correct
global marker and ID counts, unchanged stationary partners, exact
clock, and agreement of integrated kinetic and particle work to
2e−8 of initial electric energy. Check the motion of each mobile
particle against its own opening CIC force at the finest h. Require
maximum vector error below 0.0015 A h. The same test must reject a
reversed electric force, omitted gather and swapped polarizations.
Use local 2, 4 and 8 MPI ranks. Peak process memory includes compilation.
This short-time test makes no claim about stochastic ion density,
long-time heating or multi-node scaling.
