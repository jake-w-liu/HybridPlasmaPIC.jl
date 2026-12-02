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
