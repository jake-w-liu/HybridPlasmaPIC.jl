# An initial Boris half kick for the joined hybrid split

The original joined split misses the alternating-step error limit in
[Case 48](../../../validation/48_collision_split_order/README.md#results).
The serial error is **2.050%** at mean step 1/4. The
[pencil comparison](../pencil_hybrid_order_2026_12_27/README.md)
also found 2.065% on two wider layouts. The limit is 1.5%. The new
opt-in `split=:coulomb_joined_boris_coulomb` changes only the initial
kick and gives **1.091%** for the same serial problem. The fully direct
method remains more accurate here at 0.936%. The default Lie method,
the original joined method and their restart identities are unchanged.

## Why the opening matters

Write a perpendicular velocity as `z = vx + i vy`. In a constant axial
field with no electric force, put `a = Ω h/2`. The original backward
Euler extrapolation multiplies `z` by `1 + i a`. A full Boris kick
multiplies it by `(1 - i a)/(1 + i a)`. The product gives
`(1 - i a) z`, increasing the perpendicular kinetic energy by the
fraction `a²` on the first step. A single half kick rotates by
`-2 atan(a/2)` and preserves speed. After that, both joined methods
map an opening scatter back by half the preceding interval and advance
by half the sum of the preceding and current intervals. The direct
method instead uses another half kick from integer time.

[orbit.jl](orbit.jl) follows two opposite streams on four NGP nodes.
One ion of each species occupies each node. Only the self channels are
active, leaving no partner. The electric field and the number of random
draws stay zero. With unit gyrofrequency the Euler opening gains 2.778%
for a first interval of 1/3 and 0.694% for 1/6. For both Boris openings
the measured first kinetic energy change was zero. Undoing the two
intervals of field rotations recovered the initial velocity to within
1.5e-8 in Float32 and 7e-17 in Float64 in [both orders](orbit.txt).
This reversibility check applies only to the frozen rotations. Scattering,
the predictor, migration and field evolution have no such test here.
All-zero logs select the bare hybrid update, including its prime.

The [independent linear calculation](../collisional_hybrid_clock_2026_12_27/prime.jl)
uses a matrix exponential for the exact mode, exponential damping for
the collision halves and analytic rotations. [Five levels](prime.txt)
from 1/2 to 1/32 separate the first kick from all later kicks. At mean
interval 1/4 the relative errors are

| First kick | Later kicks | 1/3 then 1/6 | 1/6 then 1/3 |
| --- | --- | ---: | ---: |
| Euler prime and full kick | Joined | 2.0416% | 1.2515% |
| Euler prime and full kick | Direct | 1.8915% | 1.0847% |
| Boris half kick | Joined | 1.0838% | 1.0132% |
| Boris half kick | Direct | 0.9266% | 0.8414% |

All eight linear slopes approach two. The original long-first failure
comes mainly from the initial extrapolation. Switching later kicks alone
would leave it above the limit. Reversing the order reduces the first
interval and does not constitute the original acceptance test.

## Seeded serial wave

[wave.jl](wave.jl) and [first_order.jl](first_order.jl) keep the original
Case 48 wave, settings and checks.
Each problem uses two cold ion species, 65,536 markers per species per
cell, four cells, four field subcycles and 16 independent seeds per
level. The measured amplitude at times 1 through 8 is compared with the
[linear reference](../../../validation/48_collision_split_order/reference.jl).
Cross-products of distinct seeds estimate the squared relative error.
The slope uses the two finest levels. Uncertainties are one jackknife
standard error. The order tolerances are 0.30 for a slope of two and
0.35 for a slope of one. Every slope has a 0.10 standard error limit.
The error limit of 1.5% applies to the two second-order rows at 1/4.

| Collision law and split | Seeds | Slope | Error at 1/4 | Checks |
| --- | --- | ---: | ---: | ---: |
| [Exact mean, one-sided control](controls.txt) | 481–528 | 1.3262 ± 0.0109 | 3.2914% ± 0.0093% | 2/2 |
| [Exact mean, equal steps](two_sided.txt) | 529–576 | 1.9932 ± 0.0156 | 0.8630% ± 0.0089% | 3/3 |
| [Exact mean, alternating steps](unequal.txt) | 577–608 | 2.0863 ± 0.0112 | 1.0912% ± 0.0080% | 3/3 |
| [Takizuka–Abe, equal steps](controls.txt) | 609–656 | 1.0602 ± 0.0222 | 1.4896% ± 0.0129% | 2/2 |

All 10 checks passed. Both first-order controls use 1/4 and 1/8 for
the slope and have no error limit at 1/4. The one-sided method keeps
the original Lie ordering. The [independent replay](replay.jl) reads
all 176 recorded histories, applies one matrix exponential repeatedly
and sums products explicitly over unordered pairs. Its [estimates](replay.txt)
agree with the Case 48 implementation to within 1e-10.

The evidence concerns a linear helical wave with bounded scattering
rates. It provides no general convergence order for velocity-dependent
collisions, other closures or a distributed production run.

## Restart and cost

[lifecycle.jl](lifecycle.jl) uses 1,024 markers per species per cell
(8,192 total), seed 593 and alternating 1/3 and 1/6. A [writer](write.txt)
saves after 0, 1 or 3 steps. A fresh [reader](read.txt) loads over two
accepted steps and continues to step eight. For all three two-sided
methods, both raw and archive restore matched the SHA-256 of the
serialized checkpoint state including the RNG at both boundaries
(18 continuations). The saved step number determines whether the
stored kick is the initial half kick or a later joined kick.
The [earlier reader](legacy-read.txt) from before the new policy
continued all 12 existing-policy files with the same digests. Its
collisional owner matches `4cd0d1ba` (Git blob
`14d8bc958f65b15f079625a0b62c895f195210e2`).

The [warmed measurements](cost.txt) rotate policy order over nine trials,
checking each against the policy's uninterrupted digest. Times in the
table are medians in ms. Diagnostics read phase and work. Load times
exclude creating the destination. These are single-host measurements
with concurrent work and filesystem caching.

| Policy | Setup | Eight steps | Bytes for eight steps | Diagnostics | Raw save / load | Archive save / load |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original joined | 0.784 | 58.017 | 402744 | 0.066 | 16.541 / 3.650 | 83.645 / 4.642 |
| Direct | 0.656 | 58.887 | 402632 | 0.069 | 17.059 / 3.433 | 81.526 / 4.403 |
| Initial half kick, joined | 0.922 | 58.352 | 402744 | 0.060 | 19.384 / 3.668 | 81.518 / 5.094 |

The [serial suite](serial.txt) passed 396 checks, including independent
dense solves, zero logs, a failed opening after a draw followed by an
identical retry, restored first intervals and rejection across policies.
The [four-rank suite](pencil.txt) passed 370, 370, 330 and
330 checks per rank. The added case uses PCS, variable intervals and
the SHA stream. It compares with serial stepping, live repartition,
file restore and a change of rank count. The distinct integrator and
collision keys are both tested. The suite also covers the Philox
stream on other cases. The [distributed wave](../pencil_hybrid_order_2026_12_27/README.md#initial-boris-half-kick)
passed all ten weak-order checks on both meshes and all four layouts. A [separate rollback test](rollback/README.md)
covers particle and field snapshots.

## Reproduction

Run from the checkout root in an environment developed against this
checkout. These runs used Windows, Intel Core Ultra 7 265K, Julia 1.13.5,
FFTW.jl 1.10.0, MPI.jl 0.20.29, PencilFFTs 0.15.4 and Microsoft MPI
10.1.12498.52. Each process used one Julia thread and one OpenBLAS
thread. Use a new writable directory for the checkpoint files.

```powershell
$d = 'benchmark/measurements/collisional_hybrid_opening_2026_12_27'
$scratch = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
$env:OPENBLAS_NUM_THREADS = '1'
$flags = @('--startup-file=no', '-t1', '--heap-size-hint=800M', '--pkgimages=existing')
julia @flags "$d/../collisional_hybrid_clock_2026_12_27/prime.jl"
julia @flags -O0 "$d/orbit.jl"
julia @flags "$d/wave.jl" unequal
julia @flags "$d/wave.jl" two_sided
julia @flags "$d/first_order.jl" $scratch 481 528
julia @flags "$d/first_order.jl" $scratch 609 640
julia @flags "$d/first_order.jl" $scratch 641 656
julia @flags "$d/first_order.jl" $scratch
julia @flags "$d/replay.jl"
julia @flags "$d/lifecycle.jl" write $scratch
julia @flags "$d/lifecycle.jl" read $scratch
julia @flags "$d/lifecycle.jl" cost $scratch
julia @flags -O0 --check-bounds=yes test/runtests.jl integrators/collisional_hybrid
```

For the earlier reader, select an environment developed against
`4cd0d1ba` and run the same `lifecycle.jl` with `legacy-read $scratch`.
The scripts keep the full one-sided control and split the Takizuka–Abe
seeds across two processes. The report reads every saved seed in order.
`replay.jl` needs only the recorded text files.

The MPI test used four local ranks at `-O0` with a separate test
module on each rank, as in the [test harness](../../../test/runtests.jl).
The [single-file driver](pencil.jl) reproduces that setup under
Microsoft MPI. Select the MPI environment before starting Julia.

```powershell
$exe = julia @flags -e 'print(joinpath(Sys.BINDIR, "julia.exe"))'
$mpi = julia @flags -e 'using MPI; print(first(MPI.mpiexec().exec))'
& $mpi -n 4 $exe @flags -O0 "$d/pencil.jl" $scratch
```
