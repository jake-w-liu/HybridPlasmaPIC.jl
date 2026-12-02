# Checks of the fresh open box

Runs below are new computations from the physical drivers, not reconstructions of the archive RNG. The pinned manifest SHA-256 and exact run settings accompany the evidence; the CLI commands and output schema are in [README.md](README.md). Large particle arrays are intentionally not in this repository. Signs are not acceptance thresholds for a particular random seed.

**Small end-to-end check.** Julia 1.13.1, `Nref=4096`, seed 744, production physical coefficients, steps 0.04/0.0025. The independently verified chronology has 4,004 preparation steps plus 161 per branch, 165 + 21 + 21 complete marginal pairs, and 1 + 8 + 8 full marker checkpoints. Maximum independently recomputed raw energy/momentum budget discrepancy is `5.35e-14` or less. The falling current zero is `160.09146352957504`; reset mean and covariance differences were `8.75e-17` and `4.45e-16` or less; ions and main RNG unchanged. An independent complex-velocity oracle checked all 540 fresh signed pole rows: maximum unscaled residual `4.93e-13`, maximum residual divided by K² `5.90e-10`.

| Small case (retained / reset) | End-of-fall signed P | `K=0.14` signed growth / ωpe |
|---|---:|---:|
| nominal | −0.0196315 / −0.0312805 | −5.61302e−5 / −7.18059e−5 |
| ramp half-step | +0.0981739 / −0.0953636 | +1.29520e−4 / −1.48421e−4 |
| original fall 0.3 | +0.0374649 / +0.0364598 | +2.75340e−5 / +2.58962e−5 |
| slow fall 0.5 | +0.1153224 / −0.1338515 | +1.66040e−4 / −1.98246e−4 |

In particular, the small nominal retained state is **damped**, and the small original-fall reset is **growing**. These are not replications of the paper signs. Changing the ramp step changes the draws, so a difference here is not a pathwise temporal truncation error. A 24-replicate small nominal retained marker bootstrap at the end of fall (seed 744150) gave conditional quantiles `[-0.197724, −0.030814, +0.088018]`, 9 positive margins above `1e−5`, no absent minima. This low-count pilot is not a paper uncertainty estimate.

The scoped Julia tests cover an independent Legendre-law quadrature, three-vector pair invariants, odd and unequal species counts with unchanged unused marker capacity, collision-frequency first/second angular moments, thermal inflow, finite-step flux reinjection and bath statistics, source budgets, interpolation/event boundaries, independent seeds and full-covariance reset. They also exercise exact restart through the next stochastic steps, reject a changed driver prefix, corrupt coordinates and absent checkpoint, and verify the full-3V bootstrap constraint. Deterministic equality is used for restart and unchanged components, **not** as evidence of agreement with an independent stochastic calculation.

## Nominal full-count preparations

Two fresh Julia runs on arm64 macOS 26.5.1, Julia 1.13.1 (Manifest SHA-256 `d70e54a025c8be5efb2938284bf17bbd8c9bcba5a87457c7651270daa1382a8a`); independent verification used Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0. Each used `Nref=200000`, seed 744 or 746, 4004 preparation steps and 161 steps on **each** fall-0.15 branch, with 414 fresh marginal pairs across the two cases. Both ran through τ=160.4. The end-of-fall response slice is earlier, τ=160.15 (`Ne=206464`, `Ni=210487`). Cumulative source and work ledgers in each branch include preparation; subtract the cutoff ledger for branch-only increments.

| Seed / branch | Fresh signed P | Fresh signed growth / ωpe at K=0.14 | Same realized ambient, no perturbed beam |
|---|---:|---:|---:|
| 744 retained | +0.0718964932 | +8.25634521e−5 | +5.55910788e−5 |
| 744 reset | −0.0669008595 | −1.11564283e−4 | −1.31574899e−4 |
| 746 retained | +0.0574736658 | +5.95881405e−5 | +3.30041427e−5 |
| 746 reset | −0.0468476256 | −9.04756651e−5 | −1.11785174e−4 |

All four full-beam margin and growth signs agree with the pinned **independent** paper realizations; magnitudes differ. Across both species and all four states, maximum piecewise-linear binned CDF difference to those realizations is 0.002180 and maximum relative Frobenius covariance difference is 0.005098 (rounded up). The full-beam independent Faddeeva + energy/pitch residual at K=0.14 is below `9e-15`. At the reset event the largest mean/covariance errors across seeds are `9.46e-17`/`3.11e-15`. Maximum current error across all steps and stages is `2.64e-14`, max energy budget error `1.07e-13`, and max independently reconstructed raw checkpoint momentum/energy budget error `2.05e-14`. These are numerical closure checks, not uncertainty estimates for the plasma.

The separately timed end-to-end runs took 2025.29 s and 2028.13 s wall time under a shared load; peak footprints were 707,495,064 and 705,823,920 bytes (744, 746). The verification-only comparison of the freshly generated heat table with the recipe table found RMS cosine difference `4.33e-8` or less; for `1e-5 < q < 1−1e-5` the maximum was `1.91e-11`. The independent strength-law quadrature at the seven unit-test probes measured maximum dipole/quadrupole deviations `1.38e-5`/`2.62e-5`. The source of the rare tail table difference was not separately isolated; it was not removed or fitted to particle output.
