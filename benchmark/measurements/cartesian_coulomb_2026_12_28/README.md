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
