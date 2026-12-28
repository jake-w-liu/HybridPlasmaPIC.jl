# Cartesian Coulomb scattering on the RTX PRO 4000

The specialized D1 solver at `aefab53f` accepted a changed transverse
velocity on raw save and archive. Both replacement files failed to
load. After `d37f5607` the two D1 suites passed 2,093 checks each on
[CUDA.jl 6.4.1](d1writer641.txt) and [6.6.0](d1new.txt), including
file preservation for self, matched, cyclic and physical scattering.
The subsequent loss of a nonzero kick to underflow was corrected in
`c326462c`. The Cartesian extension uses the same pair rotation.

## Angular diffusion plan

Start with two equal unit masses per cell, on the same cell center
with opposite z velocities of magnitude 1/2, zero charge and weight
one. Each relative speed stays one up to rounding. Over time 1/4
neither particle can leave its cell. The test isolates angular
diffusion. It cannot measure mesh convergence of a charged plasma.

Set the coefficient to 2 and the speed floor to 1/8. For K steps
the one-event variance is 1/(2K). With a normal variate Z the polar
cosine c is (1 − vZ²)/(1 + vZ²). Azimuthal symmetry makes Legendre
moments multiplicative. After K steps the mean Pₗ is E[Pₗ(c)]ᴷ.
Use independent normal quadrature for orders 1, 2 and 4. Test the
first moment and hold out the second. Their sampling variances follow
from x² = (1 + 2P₂)/3 and P₂² = 1/5 + 2P₂/7 + 18P₄/35.
Use 65,536 cells per seed, eight seeds 857–864, and K = 4, 8, 16, 32.
Require both means within five standard errors of their discrete
targets at each level.

The continuous small-step limit is exp(−ℓ(ℓ+1)/2). Its leading weak
error is first order. Integrating the discrete law gives visible
pre-asymptotic curvature at these levels. Fit log errors against log K,
report the slope with a paired leave-one-seed-out jackknife, and
require exponents 0.70–1.20. At K = 8 group disjoint samples in
blocks of 64, 256 and 1,024 cells. Require RMS errors within 20% of
the analytic standard errors and a fitted exponent 0.40–0.60.
Run D2 Float32 CIC and D3 Float64 PCS with one Julia and BLAS thread.
Verify every particle's cell, three momentum components and relative
speed. The cross-species and coupled-field checks are separate.

## Angular diffusion results

Run [angular.jl](angular.jl) from the root of the checkout with
`--startup-file=no --threads=1,0 -O2` in a CUDA project containing
the checkout. On Windows, Julia 1.13.5, driver 596.36, [CUDA.jl
6.4.1](angular103641.txt) and [6.6.0](angular1036.txt) each passed
654 checks and returned identical fitted values. The largest absolute
standardized deviation of the measured angular moments was 2.634.

| Mesh and storage | Moment | Weak time exponent ± jackknife SE | Sampling exponent |
| --- | --- | ---: | ---: |
| 256 × 256, Float32 | P₁ | 0.813 ± 0.019 | 0.490 |
| 256 × 256, Float32 | P₂ | 0.972 ± 0.043 | 0.505 |
| 64 × 32 × 32, Float64 | P₁ | 0.813 ± 0.019 | 0.490 |
| 64 × 32 × 32, Float64 | P₂ | 0.972 ± 0.043 | 0.505 |

The two meshes intentionally give the same number of linear cell
addresses and reuse the same seeds. They are paired precision checks,
so their samples cannot be combined as independent observations.

## Device regression and independent endpoints

The Cartesian patch extends the sources at `c326462c`.
Run `test/runtests.jl device/cuda_cartesian_coulomb device/cuda_collision_statistics device/cuda_electrostatic` outside MPI.
[CUDA.jl 6.4.1](cx104test641.txt) and [6.6.0](cx104test6.txt)
each passed 10,952 checks. This includes changed-count loading,
both file formats, latest velocity and receipt corruption, an
aliased witness and preservation of good files after a refused write.
An initial fixture predicted five cross pairs for cells containing
(3,3) and (2,1) markers. The default policy matches the smaller count
in each cell, so the correct counts are four for matched pairing and
five for cyclic reuse. The test now checks both.

[The independent program](run-oracle-cartesian.jl) uses an
[independent Philox generator and rotation](oracle103.jl). It compares
against post-field velocities, checks every event count, differences
the represented energies and momenta exactly, and tests deliberately
incorrect maps. Those controls include the sign, full rather than half
triplet rates, the opening cell, a missing dimension, transposed axes
and an incorrect cell volume. [The 6.4.1 run](cx104oracle641.txt)
passed all 253 comparisons. Its largest velocity error was
6.94 × 10⁻¹⁶. Run the program from the repository root with one Julia
and BLAS thread.
[The 6.6.0 run](cx104oracle6.txt) also passed all 253 checks.

## Historical cell counts

A separate review of `c3713548` reproduced two impossible histories.
Four rows of each species with zero self events fill all four cells.
Every step must have four cross events. The reader admitted seven
matched events or nine reuse events across two steps. It also allowed
odd earlier reuse totals when both species had two markers on two
cells. In that case each interval contributes either zero or two.

The common CUDA and Metal reader now bounds excess occupancy using
the self event and triplet counts. It checks earlier and latest
intervals separately, including a two-cell lower bound when reuse is
active. These are necessary conditions. Historical cell membership
is unavailable. [The CPU oracle](occupancy.jl) enumerated 996,768
occupancies, 1,409,404 mixed interval and additional species cases,
and 256 pairs of sizes and history lengths for two-cell reuse.
[All 268 tests passed](occupancy106.txt). The three GPU files
`device/cuda_cartesian_coulomb.jl`, `device/cuda_collision_statistics.jl`
and `device/cuda_electrostatic.jl` passed 2,583 checks each on
[CUDA.jl 6.4.1](cross106test641.txt) and [6.6.0](cross106test6.txt)
with Julia 1.13.5, one thread, `-O1 --check-bounds=yes`.
Physical Metal remains open.

## Transfers and fresh processes

Use [measure.jl](measure.jl) from each repository root with a private
project, Julia 1.13.5, one Julia and BLAS thread and scalar indexing
disabled. The script takes `write DIR` or `read DIR`. It calls CUPTI on
three steps after five untimed steps. The next 16 steps give the
medians below. CUDA.jl 6.4.1 and 6.6.0 ran on the same RTX PRO 4000
under WDDM. Other workstation jobs ran concurrently, so these wall
times describe the observations and cannot rank the versions.

| Writer | Problem | Rows | Step ms | Host allocation B | Download B / calls | Device copy B |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 6.4.1 | D1 Float64 CIC | 1,024 | 7.12 | 51,240 | 400 / 17 | 24,576 |
| 6.4.1 | D1 Float64 CIC | 65,536 | 2.08 | 99,760 | 400 / 17 | 1,572,864 |
| 6.4.1 | D2 Float32 CIC | 1,024 | 3.53 | 153,320 | 712 / 30 | 12,288 |
| 6.4.1 | D2 Float32 CIC | 131,072 | 9.67 | 354,688 | 712 / 30 | 1,572,864 |
| 6.4.1 | D3 Float64 PCS | 512 | 1.72 | 59,216 | 304 / 13 | 12,288 |
| 6.4.1 | D3 Float64 PCS | 65,536 | 6.12 | 111,328 | 304 / 13 | 1,572,864 |
| 6.6.0 | D1 Float64 CIC | 1,024 | 1.05 | 19,696 | 408 / 17 | 32,768 |
| 6.6.0 | D1 Float64 CIC | 65,536 | 1.42 | 23,504 | 408 / 17 | 2,097,152 |
| 6.6.0 | D2 Float32 CIC | 1,024 | 2.58 | 41,280 | 716 / 30 | 12,288 |
| 6.6.0 | D2 Float32 CIC | 131,072 | 5.19 | 57,984 | 716 / 30 | 3,670,016 |
| 6.6.0 | D3 Float64 PCS | 512 | 1.33 | 24,432 | 312 / 13 | 12,288 |
| 6.6.0 | D3 Float64 PCS | 65,536 | 5.64 | 29,120 | 312 / 13 | 2,097,152 |

The D2 case evolves opposite charges with physical self and cross
rates. The D1 and D3 cases isolate self scattering. The device copies
grow with particle count but host transfers stayed fixed. No step
uploaded data. Setup, diagnosis, raw and archive measurements are in
the [6.4.1 writer](cx104w641.txt) and [6.6.0 writer](cx104w6.txt)
logs. These used the solver in `c3713548`. Each passed 96 checks.
A [6.6.0 process](cx104r6.txt) read the 6.4.1 files, and a
[6.4.1 process](cx104r641.txt) read the 6.6.0 files. Each passed 108
checks including exact state at step 24 and continuation to step 25.
Runtime provenance was excluded from the comparisons.

## Earlier D1 rotation

A [separate writer](cx104parent6.txt) at `d37f5607` used
`write cx104parent legacy`. The new, untagged reader
[failed](cx104compat6.txt) at 1,024 rows even on the same CUDA.jl
6.6.0 installation. Both the trajectory and the last kick disagreed.
The underflow check at `c326462c` had changed the arithmetic selected
by the compiler. Replaying the last stage on the exact saved input
with the check in place changed 15 of 3,072 velocity components and
844 of 196,608 for the larger problem. The largest difference was
1.11 × 10⁻¹⁶. Removing the check in the probe or explicitly fusing
the longitudinal term recovered every old component. Fusing the
other product left 5,064 differences on the larger problem.

[The probe](contraction.jl) builds temporary kernel variants from
the two source trees in a separate process. To reproduce the
[comparison](cprobe.txt), keep the old writer directory and name the
6.4.1 output from the preceding section `cx104data641`. Supply both
checkout roots, then the parent of the two outputs. The probe uses
internal interfaces at the two recorded revisions.

For these old files use `read cx104parent legacy_fma` with the
corrected reader. The constructor selects the contraction before
the first step or replay. The underflow rejection stays active. An
old untagged configuration must agree in every other field and the
full stage must replay exactly. Newly written files bind the explicit
order. [6.4.1](rot109old641.txt) and [6.6.0](rot109old6.txt) passed
44 checks each, including both files and step 25. With default
arithmetic the two other writer sets again passed 108 checks each
on [6.4.1](rot109same641.txt) and [6.6.0](rot109same6.txt).

The three bounds-checked regression files from the count study passed
2,602 checks on [6.4.1](rot109test641.txt) and [6.6.0](rot109test6.txt)
with this change. The additional checks include a one-ulp alteration
of a velocity, a changed receipt, a wrong seed, an unrecognized order
and a kick lost to underflow.
