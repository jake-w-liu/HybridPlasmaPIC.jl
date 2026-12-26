# Prescribed Coulomb rate at variance one

The standalone single-population method divides every weight by the
largest before averaging. If the original weights are 1, 1, 5, 5 the
mean is three. At unit relative speed, unit interval and coefficient
three, scattering the first two particles must use a Gaussian. Rounded
normalized operands selected an isotropic angle at this equality in
both hardware precisions. With a controlled first draw of 0.5 and
initial axial velocities 1 and 0, this gave 0.5 instead of 0.8 for
the first particle. The [regression](../../../test/particles/coulomb_scattering.jl)
includes an [Xoshiro replay](coweights2.txt), odd populations and
nonzero subnormal normalized weights on both sides of the transition.

[Independent rate trials](boundary.jl) use 256 populations per precision.
For each first pair, compute the threshold as a rational, round the rate,
and test that value and both adjacent rates. Reconstruct the expected
branch from the original weights, speed, interval and actual supplied
coefficient. An odd population's first pair uses a half interval.

| Precision | [Before](co4old.txt) | [After](co4new.txt) |
| --- | ---: | ---: |
| Float32 | 733 / 768 | 768 / 768 |
| Float64 | 686 / 768 | 768 / 768 |

The cost runs use Julia 1.13.5 on one Core Ultra 7 265K thread.
The earlier solver is from `8f5211d1` with the PEC stream change, the
later from `56a31163` with this repair. Precompute the permutation so
one quarter of the particle count gives active pairs of unit relative
speed and equal weight. The remaining pairs have no relative motion.
An exactly represented ratio is used for the timing case at variance
one. All eight output digests matched. Times are medians of eleven
calls after three warmups. Both ordinary-rate profiles at both sizes
used zero scratch allocation with caller workspaces.

| Precision | Particles | Ordinary rate, ms before → after | At threshold, ms before → after | At threshold, MB before → after |
| --- | ---: | ---: | ---: | ---: |
| Float32 | 4,096 | 0.056 → 0.058 | 2.757 → 1.138 | 3.056 → 0.811 |
| Float32 | 32,768 | 0.521 → 0.514 | 23.593 → 8.708 | 24.445 → 6.488 |
| Float64 | 4,096 | 0.066 → 0.064 | 3.034 → 1.311 | 3.056 → 0.852 |
| Float64 | 32,768 | 0.684 → 0.599 | 24.251 → 10.652 | 24.445 → 6.816 |

A single exact integer sum is shared across close comparisons in one
permutation. BigFloat requires separate terms across unbounded exponent
gaps. The [bounds-checked tests](co3.txt) passed 2,550 checks including
the separate local-channel integrators and their restart histories.
Run the driver against each checkout via an isolated Julia project.
Pass `prior` only when recording the original discrepancies.

```sh
julia --startup-file=no -t1 benchmark/measurements/coulomb_threshold_2026_12_27/boundary.jl
julia --startup-file=no -t1 --check-bounds=yes test/runtests.jl particles/coulomb_scattering particles/coulomb_local particles/collisions integrators/collisional_hybrid integrators/collisional_electrostatic integrators/collisional_empic
```
