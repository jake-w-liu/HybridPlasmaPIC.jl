# P38 and M063 independent marker noise check

Parent bd6ae3e4. Use the 60 MHz two-species C-Mod problem, the
3 × 5 × 3 mesh, a midpoint map, 64 poloidal samples, a single
surface at 0.4, power 512 and four accepted steps of 1/16384.
Use 24 draws at P = 1, 4, 16 markers per cell. Seed Xoshiro
with 2430000 + 100 P + draw. Perturb radial, poloidal and toroidal
positions independently by up to 1/8 cell, at fixed total charge in
each cell. Keep the original ray controls and reference tolerances.

Reconstruct the sampling row independently by bisection on the
Solovev surface in SI units. With independent uniform X and Y on
[-1,1], the CIC density contribution times P equals a + b X + c Y +
d X Y. The toroidal average removes its third coordinate. For each
draw require a relative density error below 1e-12, show that the
pressure product stays fixed at launch, and compare the first
absorbed fraction against 16384 independent SI RK4 steps within
2e-7 absolute. The cumulative dose and charge must close on
every simulation and kinetic energy must grow from zero.
Reverse the poloidal sign, omit the cross term or omit the radial
end weights as three negative controls. Each alternative must miss
the opening density tolerance for at least one draw per level.

The density variance is the sum over cells of (b²+c²)/3 + d²/9,
divided by P. Predict the first absorbed fraction's standard
deviation using the SI response derivative at constant pressure.
Use the original radial noise screen, 0.5 to 1.5 times each predicted
RMS, strictly decreasing RMS with endpoint order in [0.25, 0.75].
The held-out observable is the four-step cumulative absorbed share
with the same order interval and monotonicity. Report the standard
error propagated from the sample variance of the squared deviations.
Record every seed and the peak process memory. This is a short
serial CPU study without walls, conversions or experimental data.
