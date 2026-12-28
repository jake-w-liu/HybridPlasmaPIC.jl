# Cartesian finite sources on the RTX PRO 4000 Blackwell

## Study design

Measure end-of-step birth times against an exponential optical clock
of rate 2 through time 1/2. Start from an empty domain. The expected
fraction of ionized neutrals is 1 − exp(−1). Use eight seeds 645–652,
16,384 independent lifetimes per seed, and the same draws at 4, 8, 16
and 32 steps. Set binding and photon energy equal to isolate the clock
and deposited charge. Every new velocity and field must then be zero.
Use an independent CPU Philox implementation and compare the full sorted
ordinal sequence, the event counts at every boundary and all represented
birth positions. Use a separate above-threshold first interval for
three-dimensional recoil. Check directions and exact represented
energy accounting, including downward rounding.

For each lifetime t in the accepted population, define delay as
the recorded birth time minus t. Require 0 ≤ delay < dt and a fitted
mean delay order of 0.9–1.1. At a fixed horizon, group the draws into
disjoint blocks of size 64, 256 and 1,024. Require RMS fluctuations
within 20% of the binomial standard error and an exponent between
0.4 and 0.6. Require the complete count, each coordinate mean and
each of the six orientation counts to fall within five standard
errors of their laws. Paired precision runs share seeds.

## Cost and compatibility design

Run [measure.jl](measure.jl) on the physical GPU outside MPI in a
Julia 1.13.5 CUDA-enabled project, with one Julia and BLAS thread.
Save raw and archive files with `write DIR`, then in a second
process on the other CUDA.jl version use `read DIR`. Swap the writer
and reader. Exclude runtime provenance only. Require identical
trajectories, both file restorations and the next interval at steps
23 and 24. Track setup, three CUPTI intervals, 16 subsequent positive
growth steps, diagnosis, file sizes and restarts. Require less than
4,096 bytes in each host direction per profiled step. Compare two
source sizes and both dimensions. Any copy optimization must
preserve the saved states and continuation. Report device traffic
separately from host transfers.

## Results before the storage optimization

Both CUDA.jl releases passed 1,730 assertions per run with
[hazard.jl](hazard.jl) on Julia 1.13.5, one thread, outside MPI.
[6.4.1](hz112v641.txt) and [6.6.0](hz112v6.txt) each used
131,072 draws per grid with shared seeds. The average delay fell
from 0.065142 to 0.007836 at order 1.0182. The sampling exponent was
0.5142. The count differed from expectation by 1.029 standard errors.
No coordinate or signed axis count missed by more than 1.265 standard
errors. The recoil test also included the exact represented energy
balance. These tests isolate the lifetime distribution, first kick
ordering and recoil. The coupled field refinement remains open.

The [writer on 6.4.1](gp112w641.txt) and [reader on 6.6.0](gp112r6.txt)
passed 140 and 156 checks. The [writer on 6.6.0](gp112w6.txt) and
[reader on 6.4.1](gp112r641.txt) repeated those counts. All eight
configurations matched exactly after excluding runtime provenance.
The table uses the seventh step and the median over steps 8–23 of the
writer. Times include contention. Device traffic counts explicit
device copies recorded by CUPTI. It excludes ordinary kernel loads and
stores. Every profiled step uploaded zero bytes. D2 uses Float32 CIC
and D3 uses Float64 TSC.

| Source | Grid | k | Each population at 23 | D2H bytes 6.4.1 / 6.6.0 | Device copies in bytes | Median ms 6.4.1 / 6.6.0 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Pair | D2 | 64 | 1,472 | 152 / 156 | 39,936 | 1.888 / 1.735 |
| Pair | D3 | 64 | 1,472 | 160 / 168 | 52,224 | 2.043 / 1.848 |
| Pair | D2 | 2,048 | 47,104 | 152 / 156 | 1,277,952 | 1.908 / 1.413 |
| Pair | D3 | 2,048 | 47,104 | 160 / 168 | 1,671,168 | 2.633 / 2.972 |
| Photo | D2 | 64 | 1,059 | 208 / 212 | 38,168 | 1.611 / 1.662 |
| Photo | D3 | 64 | 1,059 | 216 / 224 | 49,912 | 2.029 / 1.840 |
| Photo | D2 | 2,048 | 33,502 | 208 / 212 | 1,154,192 | 1.314 / 1.495 |
| Photo | D3 | 2,048 | 33,502 | 216 / 224 | 1,509,328 | 2.114 / 2.378 |

## Development controls

The first D3 Float64 PCS photoionization trial with the ordinary
atomic sum restored both snapshots but failed both comparisons after
one more step. The [failure excerpt](prototypes.txt) and
[successful rerun](gp111smoke.txt) use the same
[continuation check](continuation.jl). Both Cartesian source models
now always select signed bins. An early coordinate oracle evaluated
the motion in a single rounding. Four checks disagreed on the second
and third Float32 steps. The regression now performs each addition
in sequence and checks both stored halves exactly.

The first signed implementation over `452ec49b` passed 10,458 checks
on [6.4.1](gp112test641.txt) and [6.6.0](gp112test6.txt) in the
growth, Cartesian Coulomb and electrostatic selections. The preceding
cost and sampling measurements are for this version.

An independent audit then changed only the internal ID origin before
the first birth. Both sources could publish duplicate or skipped IDs.
The [guarded 6.4.1](fixed641.txt) and [guarded 6.6.0](fixed6.txt)
runs passed 2,517 and 2,930 assertions respectively, including 832
in the updated package selection for growth. The independent checks
include an unequal prefix, cardinal spline references, 255–257 and
513 births, rejection of an unrepresentable position after allocation
and reload before the first event. The larger 6.6.0 run includes
additional history and near-threshold controls.

To repeat the independent checks, pass one writable scratch directory
to [full.jl](independent/full.jl) on 6.6.0 and then the same directory
to [suite.jl](independent/suite.jl) on 6.4.1. Use one Julia thread,
`--startup-file=no --check-bounds=yes -O1` and one BLAS thread.
The original 6.4.1 reader used files from before the ID guard. The
scripts now find the package tests through the active Julia project
and store temporary files in the argument directory.

## Direct writes during growth

The storage change over `fb5d576f` puts the two kicks and drift
directly into the prefix of the larger candidate. Both kicks still
use the old count and scatter uses the old weights. Newborn rows
are filled only after the field calculation succeeds. The accepted
displacements remain readable until publication.

CUPTI recorded 16 bytes copied per old marker in D2 Float32, down
from 52. In D3 Float64 the counts fell from 68 to 20. The remaining
copies move the weight, ID and tag. The saved traffic is 69.2% and
70.6% respectively on every profiled growth interval. The active
device allocation still grows with the number of markers. The
optimization does not eliminate allocation of new buffers.

At k = 2,048, the D2 and D3 counts in bytes at step seven fell to
393,216 and 491,520 for pair supply and 355,136 and 443,920 for
photoionization. Host traffic was unchanged. Across the 16 same-release
cases the median host allocations fell by 592–1,792 bytes. The median
step times fell in 12 and rose in four. In particular the largest
pair case on 6.4.1 went from 2.633 to 3.334 ms. The runs share a busy
machine and do not establish a general speed improvement.

The [copy comparison](copies.py) checks all three traces for each
case against the earlier writers above. Read their output directories
with the new program, once with the writer's version and once with
the other version. Each of the four runs passed 156 checks.
The two versions share one physical device.

| Earlier writer | Reader 6.4.1 | Reader 6.6.0 |
| --- | --- | --- |
| 6.4.1 | [same](gp114a641.txt) | [changed](gp114r6.txt) |
| 6.6.0 | [changed](gp114r641.txt) | [same](gp114a6.txt) |

The final [independent script](independent/full.jl) ran on both
[6.6.0](gp114ind6.txt) and [6.4.1](gp114ind641.txt) in that order,
with 2,930 and 2,938 passes. The eight extra assertions are the
reader's raw and archive continuation checks. The late failure
after allocation and solve preserved the original data.

In an isolated run over `e8053169` with the source and direct writes
before the ID guard, the seven growth, Coulomb and electrostatic files
passed 10,458 checks each on [6.4.1](gp113test641.txt) and
[6.6.0](gp113test6.txt). These runs give a comparison with the
earlier implementation. The first-event guard was tested separately.

## D1 source namespace follow-up

The original D1 CUDA solver accepted a modified `initial_max_id` of
three with an empty prefix on inspection and on a positive interval.
Both calls missed the expected exception, and a later snapshot no
longer matched the opening state. The same gap was present in the
Metal validation path by source inspection. Both now retain the
maximum bound at initialization or successful restore. The file
layouts are unchanged. The shared [regression](../../../test/device/support/source_history.jl)
checks both sources, both intervals and the valid first batch.

The changed D1 and Cartesian growth selections on the physical GPU
passed 1,613 checks per version with bounds checking on [6.4.1](org115test641.txt)
and [6.6.0](org115test6.txt). The base for these isolated changes was
`fb5d576f`. The selectors were `device/cuda_electrostatic.jl` and
`device/cuda_cartesian_growth`. The [Metal job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52236618545/job/161536295412)
on `81962ad2` passed [3,679 checks](metal115.txt) in seven files,
including 629 electrostatic checks with Julia 1.13.5 and Metal.jl 1.13.0.
The runner reported a virtualized Apple GPU. Physical Apple testing
remains open.
