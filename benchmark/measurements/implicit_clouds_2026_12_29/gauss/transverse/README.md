# Transverse curl on reduced periodic grids

A spatially uniform transverse field in vacuum has zero curl. The
implicit midpoint step must leave E and B stationary. Previously the
plane check skipped every component without a corresponding coordinate
axis. On seven cells with Float32 Bz = 4,608, c = 2 and h = 1/4, the
[initial trial](original.txt) accepted an electric peak of 0.000339505
with unchanged magnetic field. The true Ampère residual was 22.25
times the absolute limit of 128 ε. On a 7 × 11 mesh at Bz = 512 the
electric peak was 0.0000401694. Thirteen of 24 equilibrium trials
instead stopped with a convergence error.

A transverse component now uses the whole array as its single plane.
The first sample is subtracted in scratch only when all samples are
close enough for exact subtraction. The field itself remains available
for work and gather. In D1 the two transverse arrays are selected
directly, avoiding construction of the generic tuple.

## Verification

For Float32 and Float64, meshes of 7, 11, 17 and 7 × 11, either
transverse electric or magnetic component, either sign and three
amplitudes, both successive steps preserved the fields exactly,
had zero initial residual and needed no Newton iteration. A separate
perturbation test compares the curl of a unit impulse over a large
constant with a direct odd Fourier series.

| Julia | Focused | Registered implicit tests |
|---|---|---|
| 1.13.5 | [1,078](r468hot.txt) | [2,335](r468suite.txt) |
| 1.13.6 | [1,078](r472hot.txt) | [2,335](r472suite.txt) |

The [first implementation](hot.txt) passed the focused suite but
the 11-cell curl took 1.78–1.88 times as long as the old operator.
With direct D1 selection the largest 11-cell ratio was 1.053 under
1.13.5 and 1.260 under 1.13.6. No measured curl allocated heap storage
on either version. The largest ratio on the four sizes was 1.260.
Each result uses eleven pairs of timed loops after warmup. These
shared-host measurements apply to the isolated operator. The
[combined JET run](r471jet.txt) had no package reports and 86 total.

Run [original.jl](original.jl) against the uncorrected source and
[hot.jl](hot.jl) on the new source. Use absolute paths from the
checkout, a test project resolving that tree, one Julia and BLAS
thread, `--startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes`.
Run `test/runtests.jl models/implicit_em` separately. The production
change was applied to `17d03b40` for these checks. The compiler
test included concurrent CUDA changes.
