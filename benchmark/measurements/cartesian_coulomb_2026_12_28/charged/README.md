# Charged cells and collision histories on an RTX PRO 4000

The two checkpoint examples in [the original run](before.txt) at
`3ae5203418aff013c1defa9271e4abce8af36275` loaded impossible
matched-pair counts, overwrote a good archive and advanced to the
next step. The [shared validator](../../../../ext/device_es_cross_reuse.jl) enforces a relation
between the self and cross counts. It changes a shared CUDA and Metal
host validator and adds CUDA regression tests. It leaves the checkpoint
schema, valid trajectories and device kernels unchanged.

## Reproduce the measurements

Run from the root of a checkout with Julia 1.13.5, CUDA.jl 6.4.1
and HybridPlasmaPIC developed from that root. These measurements used
Windows, an NVIDIA RTX PRO 4000 Blackwell and cuFFT, outside MPI. The
driver disables scalar indexing and uses one Julia thread and one
BLAS thread. Give `$dir` the directory of this README and `$project`
the corresponding Julia environment. Use the initial tree for the
first two programs.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$opts = '--startup-file=no','--threads=1,0','-O1','--check-bounds=yes','--heap-size-hint=1G'
julia --project=$project @opts --compiled-modules=existing "$dir/portable/baseline.jl"
julia --project=$project @opts "$dir/portable/moments.jl"
```

Use the corrected source in a separate checkout and point
`$project` at that checkout. Run this command from its root.

```powershell
julia --project=$project @opts --compiled-modules=existing "$dir/complete.jl"
```

The [original physics run](gpu.txt), [analytic predictions](analytic.txt)
and [final run](complete.txt) include all six means and standard errors
per field group and each fitted exponent. The complete driver runs the
independent occupancy tests, three GPU suites, the previous occupancy
enumeration, and the charged-cell and sampling studies.

## Why the historical counts can contradict one another

For cell occupancies a and b the default disjoint channel records
min(a,b) events. With N markers in each species, reaching K N matches
in K intervals requires equal counts in every cell of every interval.
When both self channels are active the two species then contribute
equal pair and triplet counts. In the absence of other active species
both totals must be even. Earlier intervals and the latest interval
obey this constraint independently.

With two markers of each species in two cells, one earlier self
event forces one earlier match. The original reader admitted two.
With three rows each, four self events and a single triplet permit
one or two matches. The original reader admitted three. The tests
alter just the accumulated cross count and preserve the latest
velocities and transfers. They check rejection on restore, advance
and write, preservation of an existing archive, and continuation on
a fresh object. The valid controls include cyclic reuse, one inactive
self channel and a third active species.

A third active species can change these parities. Three extra
markers can supply one triplet only if they also contribute three
events. Thus an odd triplet count with an even event count still
cannot accompany three matches in the third regression on a
three-cell grid. The validator tracks all four combinations of
even and odd counts for the additional populations. Two triplets
out of three or more can be replaced by two ordinary pairs in a
remaining triplet cell and two singletons. This preserves both
parities and uses no additional cells. Trying zero, one and two
triplets suffices. For each ordinary pair parity, the smallest
possible number of singleton cells is the remainder modulo four
after reserving those triplets and the required zero or one pair.

Summing counts combines parity classes by exclusive OR. Across
two intervals, the attainable set is either {0}, {0,x}, or all
four classes. Adding two further intervals leaves it unchanged.
An independent [dynamic program](portable/parity_sets.jl) checks
cell counts 2–8 and marker counts 0–128, all pairs of nonempty
parity sets, and one to sixteen intervals. The [occupancy
enumeration](portable/parity_oracle.jl) checks 13,670 occupancy
pairs and 295,230 valid aggregate histories with additional
species and up to three intervals.

These are necessary conditions on the saved history. The checkpoint
does not preserve every earlier cell membership. The public CUDA checks below exercise both package versions.
Physical Apple hardware and hosted CI require separate runs.

## Experiment and fixed criteria

Use NGP and the default charge sum in 16,384 cells. The meshes are
16,384, 128 × 128 and 32 × 32 × 16. Along the last axis the cell
width is one. In D2 the other width is 3/2. In D3 the other widths
are 3/2 and 2. Charge and mass pairs are (−1,1) for three rows
and (1,2) for two rows. All five weights equal the cell volume.
At node j along the last axis, starting at zero, add one mobile row
with charge 1, mass 4, weight per volume 9 + 8 cos(πj/2) and zero
collision rates. A uniform background of −8 leaves charge density
8 cos(πj/2) and electric field (16/π) sin(πj/2).

Each particle starts one quarter cell beyond its node along each axis.
Initial longitudinal velocities are (1, 1, −1/2, −1, −1/4) and one
transverse component is (1/4, −1/4, 1/4, −1/4, 1/8). All other
components vanish. Over 1/16 the mass-weighted velocity norm of a cell
grows by at most the norm of the integrated electric acceleration,
since each rotation preserves it. This bounds every speed by 2.82,
every displacement by 0.177 and every relative speed below the floor
of 8. The same cell and node therefore apply throughout. The active
electrostatic solve produces a stationary sinusoidal field with three
distinct values. All charge products and sums for this NGP configuration
are exact in either precision. The control requires zero charge error.

For K steps, choose physical rates giving variance 1/(8K) on each
edge of a self triplet, 3/(16K) for the heavier self pair, 3/(16K) for
each collision of the twice-used heavier row, and 3/(8K) for the other
cross event. Both self stages and all three cross encounters run each
step. The control uses the public stepper and host snapshot.

[The independent calculation](portable/moments.jl) evolves a constant, the five
longitudinal means, their second-moment matrix and the sum of the two
transverse second-moment matrices. For Gaussian half-angle tangent with
variance s, integrate the first two Legendre moments P₁, P₂ of the polar
cosine against the unit Gaussian by midpoint quadrature on [−12,12].
Doubling the node count must change both integrals by less than 10⁻¹².
For relative velocity g, azimuthal symmetry gives

```text
E[Δg_d]   = (P₁ − 1) g_d
E[Δg_d²]  = (1 + P₂ − 2P₁) g_d² + (1 − P₂) |g|²/3
```

Apply the physical mass fractions with opposite signs to the two
particles. Average the six possible triplet schedules and twelve
cross schedules independently. Multiply these maps after the electric
impulse and iterate K times. In the infinitesimal generator, replace
1−P₁ by 2s and 1−P₂ by 6s, sum the first-order terms and exponentiate.
The continuum drift difference is 0.627789539 and the half-difference
between the responses to the positive and negative fields is −0.361753154.

The device program fixes all gates before reading device results.
Use seeds 22871–22878 and K = 2, 4, 8, 16. Require the mean drift
difference, both within-cell longitudinal variances, both transverse
mean square speeds and the product of the two longitudinal means
to agree with the discrete predictions within five cell-sample
standard errors in each field group. At K = 2 reject by more than
eight standard errors each of five alternatives, using its largest
normalized residual. The alternatives omit the reuse divisor, omit
the triplet half rate, omit the field, or reduce either self rate by
a factor of five. Fit the drift error against K over all four levels.
The initial limits were 0.65–1.20. The final run uses 0.70–1.20. Report a paired
leave-one-seed-out jackknife standard error. The analytic finite-range
exponent is 0.819508.

Check event totals and final cell membership, exact nodal charge,
field error ≤ 32 ε, last per-cell collision momentum and work errors
≤ 96 ε and 256 ε, and momentum error after all field impulses
≤ 64 K ε. Here ε is the storage precision epsilon and collision
errors are per unit cell volume. Require each traced direction of
host transfers to stay under 4096 B, with a nonzero download.

## Device observations on the unmodified source

All 2,161 checks passed. The largest normalized residual in the 432
endpoint comparisons was 3.783. Each incorrect model missed at least
one observable by 46.87 standard errors or more. At the last step the
maximum absolute per-cell collision momentum and work errors were
4.48 × 10⁻⁷ and 5.12 × 10⁻⁷ for Float32, and 9.16 × 10⁻¹⁶ and
2.63 × 10⁻¹⁵ for Float64. The largest displacement was 0.093 cell
widths or less. The same seeds were reused across precision, mesh and
K, so these six runs are paired comparisons.

| D | Storage | Drift order ± SE | Step median ms | Median host B | Download B |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Float32 | 0.8196 ± 0.0349 | 4.900 | 361255 | 736 |
| 1 | Float64 | 0.8196 ± 0.0349 | 5.079 | 357024 | 744 |
| 2 | Float32 | 0.8511 ± 0.0299 | 5.400 | 371392 | 736 |
| 2 | Float64 | 0.8512 ± 0.0300 | 4.976 | 366160 | 744 |
| 3 | Float32 | 0.8278 ± 0.0293 | 5.353 | 383232 | 736 |
| 3 | Float64 | 0.8278 ± 0.0293 | 5.073 | 373040 | 744 |

Each measurement uses 98,304 rows. For the first seed at K = 16
use four warmup steps, one CUPTI copy trace and eleven synchronized
timed steps. Each trace reported 31 downloads, no upload, and
983,040 or 1,966,080 device copy bytes for Float32 or Float64.
Sampled device use ranged from 15.08 to 21.44 MB. The largest sampled
process peak including compilation was 2.155 GB. Concurrent workstation
jobs preclude a speed comparison. Snapshots and startup are outside
these step measurements.

The study checks a charged, forced finite-density ensemble with mixing
of partners inside a cell. Its fixed deposition and speed floor isolate
the collision dynamics. Transport across cells, evolving field modes,
mesh convergence, unregularized speed dependence, additional hardware
and a full P14 qualification remain open.

## Additional checks on the repaired source

The final run includes 521 Cartesian collision checks, 1,359 collision
statistics checks and 771 electrostatic checks. The original occupancy
enumeration passed 268 checks. The two new CPU test sets passed 36.
The latter include 2,088 parity comparisons against independently
constructed reachable sets. JuliaFormatter 1.0.62 verified both changed
files and the accompanying measurement programs. The workstation repeats used both tested files byte for byte.
Their SHA-256 digests with Windows line endings are

| Source | Digest |
| --- | --- |
| `ext/device_es_cross_reuse.jl` | `3f4046aeff199cf47cd45c57c843f38df18bf752da2c49687ce755bfdf85968b` |
| `test/device/cuda_cartesian_coulomb.jl` | `88f571413086f364f286c97acb1f1c34cc4464d551ae8a8e1b869f867be6708f` |

[Sampling](portable/sampling.jl) uses an independent variance prediction.
Let A and B be the mean longitudinal velocities of the species in a cell.
The total longitudinal momentum P = 3A + 4B follows the electric
impulse exactly in the model. With d = A − B the identity
49AB = P² + Pd − 12d² gives the sampling variance of d from the predicted
means of d and AB. At K = 8 standardize each cell by its field-specific
mean and standard deviation. Average nonoverlapping blocks of 64, 256
and 1,024 cells. Before running this additional check, set the limits
for each RMS error to 0.8–1.2 times the analytic standard error, and
the exponent to 0.40–0.60. As a separate test of the continuum generator,
require the maximum absolute error of a first-order extrapolation
from K = 1,024 and 2,048 to be below 10⁻⁵.

All 5,122 checks in the complete run passed. This includes the 2,161
original charged-cell checks and six additional tests of the variance,
sampling law and generator. All 24 moment reports, six fault comparisons
and six drift orders were identical to the unmodified run. The fitted
sampling exponents were 0.4711 in D2 Float32 and 0.5021 in D3 Float64.
RMS errors were 0.9748–1.0956 times their analytic predictions. The
generator extrapolation differed by at most 1.64 × 10⁻⁷.

The six step medians after the change were 5.13–5.78 ms. Host
allocation medians ranged from 357,024 to 383,232 B. Download, upload
and device copy sizes agreed with the original traces. The final
process also compiled and ran all three suites before the measurements,
so process peaks and timings cannot establish a performance difference.

## Repeats on two CUDA versions

Run complete.jl in the separate CUDA environments from the original
checkout root. The repeats overlaid the two corrected files on
2e242b8b. The first [CUDA.jl 6.4.1](charge130641.txt) and second
[CUDA.jl 6.6.0](charge1306.txt) logs each contain 5,122 passes on
the workstation GPU outside MPI. Run `python verify.py` here to
compare the reports. All 24 moment arrays, six fault reports and
six drift fits agreed exactly with the original 6.4.1 run.
The sampling and generator reports also matched the independent
corrected run.

The six traces per version each recorded 31 downloads and no
uploads. For Float32 / Float64 the 6.4.1 traces downloaded 736 /
744 B and copied 983,040 / 1,966,080 B on device. With 6.6.0
the corresponding counts were 740 / 752 B and 1,769,472 /
2,752,512 B. The two versions therefore require distinct cost
records even with identical reported physical results.

## Transport through a translating charge mode

The [moving-cell experiment](transport.jl) uses the same three grids,
two precisions, cell volumes, charges, rates and triplet and cross
pair schedules. Run from the checkout root with the two CUDA projects
as above. Both measurements used 2e242b8b with the same source and
test overlays committed at 60e6b186. The tests ran directly on the
RTX PRO 4000 outside MPI with scalar indexing disabled.

Place all particles one eighth of a cell past their node. Add 64 to
each active longitudinal velocity and set the heavy tracer velocity
to 128. Across each of four intervals of 1/64 the two colliding
populations move one cell and the charge wave moves two. Periodic
wrap occurs on every step. In the moving frame the earlier energy
bound still gives relative speeds below 8 and excursions below
0.177 cell widths in exact arithmetic. Every measured excursion from
the translating initial location stayed below 0.083 cell widths.
The grouping of collision partners within a cohort therefore remains
fixed. The nodal field and the field seen by a cohort both change.

Let S(j) be the repeating sequence (0, 1, 0, −1) indexed from one.
At step k the field at fixed node j is (16/π) S(j−2k). For the
cohort initially on j, use the average of S(j−k+1) and S(j−k)
in the two half kicks. The independent 56-component moment update
applies this impulse before the three scattering maps. It follows
all four starting phases, including the two different zero-field
origins. Each mean uses 32,768 cells pooled across eight new seeds.
The 96 means for each mesh and precision must lie within five
cell-sample standard errors. Each wrong field convention must miss
by over eight standard errors on at least one observation. The five
controls freeze the original field, use only one of the two kicks
at full amplitude, reverse the relative motion or omit the field.

Both [6.4.1](motion134641.txt) and [6.6.0](motion1346.txt) passed
1,002 assertions. All 576 mean and uncertainty pairs and their
residuals were identical across versions. The largest residual
was 2.798 standard errors. The smallest maximum miss among the
wrong controls was 95.55. Charge error was zero. Maximum field
errors were 2.06 × 10⁻⁷ in Float32 and zero in Float64. Component
and energy checks subtract the common shift and account for the
spacing at the stored velocity. Traces of the third step downloaded
736–752 B and uploaded no data. The separate diagnostic snapshots
are outside the transfer measurement.

At up to 16 cells per axis, checkpoints and archives at the second
step restored exactly and matched uninterrupted execution through
the fourth step. The experiment covers moving charged cells,
field timing and crossings with a binding speed floor. It leaves
mixing between cohorts and velocity-dependent rates open.
