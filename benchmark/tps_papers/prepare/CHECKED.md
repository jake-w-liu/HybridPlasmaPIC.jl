# Checks of the fresh open box

Runs below are new computations from the physical drivers, not reconstructions of the archive RNG. The pinned manifest SHA-256 and exact run settings accompany the evidence; the CLI commands and output schema are in [README.md](README.md). Large particle arrays are intentionally not in this repository. Signs are not acceptance thresholds for a particular random seed.

**Historical receipt boundary.** The measurements and comparisons below were checked at `132314aac48faa244db77556d05d1d4c54939f81` against v1 completion records. V1 did not bind `run.toml`; those receipts are historical, not certified v2 inputs. Preserve the original small, control, bootstrap and marginal-sign findings, including disagreements. The v2 replay described separately below does not replace the independent statistical comparison.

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

### Fresh common-checkpoint controls (200k, seed 744)

| Fall / step | End time evaluated | Retained P | Reset P | Retained growth | Reset growth |
|---|---:|---:|---:|---:|---:|
| 0.15 / 0.00125 | 160.15 | +0.06322995 | −0.06988066 | +6.81491e−5 | −1.14964e−4 |
| 0.30 / 0.005 | 160.30 | +0.04652719 | −0.06052440 | +4.13665e−5 | −1.04921e−4 |
| 0.50 / 0.0025 | 160.50 | +0.03637184 | −0.07417457 | +2.54463e−5 | −1.21220e−4 |

Each pair continued 0.25 past the response slice (321, 111 and 301 steps per branch respectively). The verifier matched the actual 3V populations, RNG, time, prefix, normalization and cumulative budgets to the same 744 cutoff, then checked the distinct reset events. All six **P signs** agree with the corresponding archive fixed-time comparison index (SHA-256 `360b12240cb2649d9b47de31da6f0fed11ca534b29b29cd9aba07cdeced4e8f5`), not all magnitudes. In particular the slower-fall retained `P−0.14²` is **positive here but negative in the archived realization**. Agreement of `sign(P)` is not agreement on every finite-wavenumber threshold. The independent scan residual at the six new K=0.14 full-beam poles is below `1.73e-14`.

The cumulative τ=0→160.15 nominal source counts give a further physical check. All four have 10,487 electron removals and 6,464 thermal additions, not a constant-size electron cloud. Residence replacements are 67,573 / 67,561 for 744 retained / reset and 67,157 / 67,162 for 746. The 744 retained cumulative work terms are field +1.6500673, count source +0.0292503, residence −0.0546352, electron fast bath +0.3168012 and proton fast bath +0.000156724 (kinetic energy per reference count). The other exact contributions are retained in the traces.

### Conditional spread and finite-K band, not just the fixed-K sign

Each branch used **200** independent 3V marker resamples of each species, restored to that branch's full mean/covariance before observing vz. Values below are P quantiles (2.5%, median, 97.5%) at τ=160.15. They are conditional on the measured moments, not independent preparation replications.

| Seed | Retained | Reset |
|---|---:|---:|
| 744 | [+0.0476735, +0.0716471, +0.0916248] | [−0.104006, −0.0660324, −0.0348853] |
| 746 | [+0.0345419, +0.0561254, +0.0815406] | [−0.0831361, −0.0486792, −0.0185960] |

All 200 retained margins in each realization exceeded `1e-5`; none of the 200 reset margins in either realization did. No minimum was absent, and the largest restored-moment error over the 800 draws was below `8.72e-15`. Peak footprint in the paired resampling runs was below 845 MB.

The independent susceptibility check covered all **1,080** fresh full/no-beam rows (135 K × 2 branches × 2 beam settings × 2 seeds). Maximum unscaled/scaled residuals were `5.12e-13` / `7.39e-10` or less. On the retained branch the new *full-beam* roots grow at 106 and 94 grid points respectively; all reset points damp. The nominal full-beam growth **sign differs from the archived retained spectrum** at 4/135 points for 744 (`0.2600:0.0025:0.2675`) and 9/135 for 746 (`0.2175:0.0025:0.2375`); all occur near the sampling-sensitive upper margin. For the two reset spectra there are 0/135 such disagreements each. No pole row or adverse result was suppressed.

### Verification limits

- This run tests two independently prepared 200k seeds, the two physical duration sensitivities and one half-ramp-step pair. It does not claim production evidence for seeds 745/747, all 18 archived bootstrap recipes, or non-end-of-fall susceptibilities. The saved intervening raw arrays and histograms are available for downstream diagnostics. This is not wave evolution or a spatial transport calculation.
- Julia RNG checkpoint continuations were verified on the named Julia version, not across versions or processor architectures. A repeated small history branch from the same cutoff reproduced the full step trace and signed response. Against **independent** stochastic runs, compare distributions and signs rather than bytes.
- Negative tests rejected an absent end-of-fall observation, a raw marker velocity changed even with its file hash recomputed, and a small run presented as a nominal case. Missing-case data or absent roots are not replaced with zero. Package-wide cross-worker integration/CI is separate from these scoped checks.
