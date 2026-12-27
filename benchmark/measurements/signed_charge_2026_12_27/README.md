# Signed charge after cancellation

Six random three-dimensional, planar and line deposits lost a nonzero
charge at a node shared by two heavy markers. A separate three-cell test
accelerated a zero-weight probe in an exactly neutral plasma.
The repaired host paths agree with the independent rational node values
and leave the probe stationary in both precisions.

## Two checks

The [driver](check.jl) puts 32,768 markers of each sign on meshes of
128, 16² or 8³ cells with unit spacing. It uses independent positions
from Xoshiro seed 918. The cold control copies positions between species.
In the unequal-weight test one marker per species moves to the origin
with weight `2^(precision(T)+9)`. Their CIC contributions cancel
exactly. The reference at the origin drops both terms and sums the other
signed products in rational arithmetic. All six original values were zero.

| Precision | Line | Plane | Box |
| --- | ---: | ---: | ---: |
| Float32 | −0.17160767 | 0.046512086 | 0.0015666771 |
| Float64 | −0.09567930741448949 | −0.0708741905972828 | −0.028110390235122008 |

For the second check put three electrons and three ions at the first of
three nodes. Both lists have weights `[2^p, 1, 1]` with the second list
reversed and `p = precision(T)`. A unit-mass, unit-charge probe with zero
statistical weight starts at the second node. Independent population sums
used to differ by 2. Removing the mean left charge (4/3, −2/3, −2/3) and
an electric field of √3/π at the probe. For a 1/32 step, explicit
`EMPIC` stored a half-step velocity near 0.008615 and
`ImplicitEMPICStepper` stored an endpoint velocity near 0.017224.
Both now return exact zeros in charge, field and probe velocity.
The [restart test](../../../test/models/implicit_em.jl) repeats the step
after loading. The [moment tests](../../../test/coupling/moments.jl)
also cover NGP through PCS, duplicated periodic stencil sites, reordered
populations, a uniform background and both charge conventions.

## Cost of preserving the small term

Julia 1.13.5 ran with one Julia, OpenBLAS and FFTW thread on the shared
Windows workstation. Each row times a full deposit of both populations.
The driver warms up three times and reports the median of seven batches
of five. A separate call measures allocated bytes. Times are microseconds
per deposit.

| Unequal weights | Original µs | First repair µs | Final µs | First repair bytes | Final bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Float32 line | 863 | 5,357 | 1,574 | 2,665,056 | 2,928 |
| Float32 plane | 1,624 | 8,125 | 3,221 | 2,788,320 | 5,735 |
| Float32 box | 3,520 | 16,962 | 7,657 | 3,114,760 | 10,943 |
| Float64 line | 732 | 4,122 | 1,038 | 2,665,280 | 2,968 |
| Float64 plane | 2,134 | 8,673 | 4,165 | 2,706,720 | 4,775 |
| Float64 box | 4,729 | 10,519 | 5,358 | 2,747,224 | 7,623 |

The [first repair](chfirst.txt) filtered nodes after expanding each
marker into an integer and exponent. The [second](chsecond.txt) checked
addresses first and detected identical opposite populations before
allocating sums. The [third](chthird.txt) reused the integer multiplier
on Windows, where a C long holds only 32 bits. The [final version](chfourth.txt)
also marks the stencil origins that can reach an affected node in D2–3.
All four attempts passed 42/42 checks. The intermediate records describe
development measurements, with timing differences between adjacent
versions on the fluctuating workstation. Only the original and final
versions are separate Git revisions.

The final unequal-weight repairs remain slower than the original
incorrect sums by factors of 1.13–2.18. The original allocated no memory.
All six final cold controls allocated zero bytes. In the random warm
Float32 plane and box, some nodes also needed recovery and times rose
from 1,987 to 3,949 µs and from 3,422 to 5,574 µs. The screen detects
severe cancellation across species. It does not certify every normally
rounded result or imply a speedup of a full integrator.

## Reproduce

Run the same driver with a Julia project developed against the revision
being measured. The [original](chparent.txt) at `f1bcb09c` exits 1
with 24 passes and 18 failures. The final run used `bf3d487b` plus
the signed charge and integer changes in this commit. The two base
revisions differ only in the separate paired current path and its tests
and documentation. Local paths in the failed log are abbreviated.
The [focused regression](cht4.txt) passed 15,046 checks including
exact integer factors, signed moments, both spectral EM integrators,
restarts and electrostatic controls. Run `test/runtests.jl` with
`utils/exact_arithmetic coupling/moments models/full_pic models/implicit_em models/empic_species models/empic_restart models/electrostatic`.
The [Python check](verify.py) compares every recorded reference, probe
and median, including the original failures.

```text
julia --startup-file=no --threads=1 --heap-size-hint=900M --project=ENVIRONMENT benchmark/measurements/signed_charge_2026_12_27/check.jl
python benchmark/measurements/signed_charge_2026_12_27/verify.py
```
