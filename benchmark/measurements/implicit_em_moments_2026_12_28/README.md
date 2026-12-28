# Checking the opening particle moments of implicit EM steps

Two equal-mass species start at rest under a uniform transverse field.
The step of 1/4 produces a positive change in particle kinetic energy.
Zeroing the closing transverse velocities while preserving this change
implies a negative opening energy. Replacing the reported momentum
change by −1/8 along the field requires nonzero initial momentum
with zero initial kinetic energy. The [earlier reader](kinetic.txt)
accepted both changes for the classical spectral and periodic Yee
models and the momentum change for the proper-velocity model.
A [neutral control](moments.txt) also accepted invalid changes.
These trials included the component forcing policy from `6f724b29`.

The [new regression](../../../test/models/implicit_em_moments.jl)
checks rejection before a step, a diagnostic or a restore can publish
an inconsistent state. The spectral pencil combines five exact sums
with the existing constraint maxima and rejects a velocity mutation
on just one rank. The necessary bounds in [the model guide](../../../docs/IMPLICIT_EM.md)
do not determine individual opening velocities.

A separate [duration control](probe.txt) used the predecessor in
BigFloat of eight times the minimum normal value with two and four
subcycles. It advanced before `c0f0c9f0` in both precisions with both
periodic and conducting boundaries. The supplied duration now has to
resolve both halves of the shortest leg. The exact limit remains valid.

## Independent numerical checks

[Uniform plasma and orbit checks](fresh.jl) use one and sixteen marker
pairs per cell and compare with the discrete midpoint rotation and the
continuous frequency √2. At 4, 8 and 16 steps to time one the temporal
orders were 1.979 and 1.995 for both populations. The [4,338 checks](mon71ind.txt)
include 4,000 periodic orbits compared with rational reduction and
high-precision conversion. Separate [charged Yee mode tests](campaign.txt)
in two and three dimensions measured orders 1.946 and 1.986 at 2, 4
and 8 steps. The maximum endpoint or current error against the
discrete solution was below 1.61 × 10⁻¹³.

The [bounds-checked tests](mon71serial.txt) passed 2,569 assertions.
The [pencil tests](pencils.txt) passed 1,094 assertions across two ranks,
1,988 across four and 3,776 across eight on one Windows host.
Each process used Julia 1.13.5 with one Julia and one BLAS thread.
The MPI tests used MPI.jl 0.20.29 and Microsoft MPI.

| Markers | Median moment check, μs | Allocated bytes | Median whole step, μs |
| ---: | ---: | ---: | ---: |
| 10 | 12.5 | 24,336 | 767.7 |
| 160 | 18.0 | 25,336 | 2,550.1 |
| 2,560 | 82.9 | 24,336 | 34,511.6 |

These medians cover eleven warm checks and five complete steps on the
shared CPU. The checks use exact rational arithmetic. A change in
their cost does not by itself predict the cost of advancing the model.

## Reproduction

From the repository root with the package in the active project run

```text
julia --startup-file=no -t1 -O0 --check-bounds=yes test/runtests.jl integrators/implicit_clock.jl models/implicit_em models/implicit_yee_em
julia --startup-file=no -t1 -O1 benchmark/measurements/implicit_em_moments_2026_12_28/fresh.jl
julia --startup-file=no -t1 -O0 benchmark/implicit_yee_em_mode.jl
```

Run `test/mpi/pencil_implicit_empic.jl` under the MPI test harness at
each rank count. The local runs included the two P18 changes on the
`3e7e4def` sources. The solver and test files here have the same
changes after formatting.
