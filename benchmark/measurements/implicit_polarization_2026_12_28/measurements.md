# Private P18 measurements

## Defects and controls

The baseline was 2a56e9cc5349faed95e16143a4c738cd687a5ee1. On an RTX PRO 4000 Blackwell with Julia 1.13.5 and CUDA.jl 6.6.0, the original six device suites passed all 4,148 checks. The private probes then detected the following.

1. The charge profile with alternating magnitude 2^60 and a prescribed uniform bias of 1 produced zero average longitudinal field and zero Gauss error. The same happened for charge 2^20 with bias 2^-36. Initial and first-step raw and archive files with the altered bias were accepted in all eight cases. The trial rejected all eight. Sign checks also rejected the loss of either bias ±2^-45, below the default absolute tolerance. Zero and ±2^-29 were stored exactly for the 2^20 profile.
2. At 2^-37, the periodic and reflecting solvers admitted a stationary Lorentz defect that exceeded the sum of the represented tolerances by exactly 2^-91, about 4.04 × 10^-28. Both circuits now reject the strict case without changing the prior snapshot and preserve the equality case. The tests repeat at 1/8.
3. The represented rows of a single species with two cancelling 2^60 streams and a residual beam sum to −0.0011642677684233977. The old device reduction reported zero particle and path work in two of three permutations. The trial recovered the reference beam value in every permutation. A second fixture compares all five reported sums with exact rational sums of their GPU rows, including kinetic work, and checks failed raw and archive replay of damaged work.

## Independent physical checks

On both Julia CUDA packages, 18 periodic intervals reconstructed by the separate 256-bit cardinal-polynomial oracle gave the following maximum errors. A particle's proper velocity, physical displacement and time-integrated current are checked separately. The force and Maxwell columns use the solver's per-component normalization.

| Drift | Current | Density | Lorentz | Ampère | Faraday | Gauss | Continuity | Signed work | Total energy change |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 9.97e-16 | 3.26e-16 | 1.04e-16 | 1.055e-12 | 8.05e-15 | 1.44e-13 | 4.03e-16 | 3.61e-16 | 1.63e-14 | 3.22e-13 |

The magnetized plasma mode converged at temporal orders 1.96854, 1.99199 and 1.99799 under alternating intervals. Three independent Picard tolerance settings 1e-6, 1e-9 and 1e-12 required 10, 15 and 20 iterations. Their errors relative to the exact midpoint map were 6.89e-7, 6.80e-10 and 6.70e-13. The PEC standing wave gave orders 1.9981 to 1.9999 in time and 1.9785 to 1.9987 in space. The independent loading polynomial converged to 136/315 with errors decreasing from 4.85e-4 to 9.92e-8 as the number of subcell layers rose from 2 to 16 at fixed grid and step.

For a co-moving charge-balanced pair, a separate reflecting-cavity control tracked three macro intervals of 80 subcycles each. Classical and relativistic impulses at t = 40 were (−2, 1) and (−2.3094010767585034, 1.1547005383792517) with exact zero electric and magnetic fields. The second macro interval ended at the right wall. Both endpoint velocities reversed correctly at the terminal contact. The third macro interval had zero net impulse.

## CUDA.jl 6.6.0 cost and continuation

Each wave setup uses one marker per cell. The medians below cover 31 warm steps on a shared machine, for steps of 1/8 or alternating 1/16 and 1/8. The oscillator uses 16 markers per cell, h = 1/8 and 80 warm samples. The full per-step measurements for the waves remain in `pairedbase.txt` and `trial6.txt`.

| Cells | Schedule | Baseline ms | Trial ms | Baseline host bytes | Trial host bytes |
|---:|---|---:|---:|---:|---:|
| 256 | fixed wave | 4.4289 | 4.4505 | 88,808 | 109,207 |
| 256 | alternating wave | 5.2495 | 4.6251 | 84,936 | 101,599 |
| 4,096 | fixed wave | 5.2263 | 6.6350 | 100,056 | 123,295 |
| 4,096 | alternating wave | 4.4618 | 5.0213 | 93,192 | 114,631 |
| 4,096 | oscillator | 6.7271 | 7.06565 | 78,248 | 96,407 |

After synchronization and three full garbage collections every 16 steps, the 65,536-marker oscillator reported 21,069,888 live bytes at all six baseline samples and 21,073,488 at all six trial samples. The 3,600-byte difference is the size of the signed work scratch. A separate single-collection magnetized run had transient usage from 22,394,016 to 48,633,856 on 6.6.0. The six synchronized samples support a bounded observation for the oscillator only.

Both checkpoint and next-step equalities held for all four waves across builds. For the fresh-process trials, a CUDA.jl 6.6.0 baseline writer saved three solvers at three boundaries in raw and archived form. A 6.4.1 trial reader restored into empty populations and continued each record. A new 6.4.1 writer supplied the corresponding records to the final 6.6.0 trial. All 18 restores and 18 continuations per leg matched bitwise after replacing only the runtime provenance. These witnesses cover the most recent interval.

The final reverse leg from 6.6.0 to 6.4.1 also passed. The second runtime's sustained oscillator reported the same six live-byte values as the 6.6.0 trial, with a warm median of 7.94765 ms and 286,263 host bytes.

## Conditioning limit

The second signed fixture has co-located weights 2^59, 1 and 2^59, trial current from opposing populations and a transverse field of 2^20. In one ordering the exact sum of represented kinetic rows is −0.4921875. The baseline reported −0.5, and the trial restored the exact row sum. Directly differencing endpoint energies in 256-bit arithmetic gives −0.9921874999999998. That extra half unit was already lost inside the individual rows. The aggregate kinetic sign changed under a different marker order in both builds. The maximum endpoint velocity error against the exact homogeneous midpoint solution was 2.24e-16, the relative field error was below 8.62e-14 and the relative total energy defect below 4.44e-17. The separate conditioning probe therefore establishes a limit for interpreting differences of large opposing energies. The new reduction does not recover rounding inside an individual row or an earlier field solve.
