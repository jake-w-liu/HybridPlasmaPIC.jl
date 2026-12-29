# Axial current with two counterstreaming clouds

A coherent shift can leave the two charge deposits unchanged even
when no electric field satisfies the longitudinal Ampère row at
the resulting current. At a fixed current the nearest raw field
is the fused product and sum E₀ − hJ. When this fails, the serial
periodic solve can now try the two directions of motion separately
among a species' heaviest markers. It starts with the largest
absolute charge to mass ratio. Before rounding this changes the
least mechanical momentum per unit of raw current.

A trial moves a resolved velocity by at most one spacing of the
opening scale. It uses the closer endpoint if the represented
mean is identical. There are at most 16 proposals. The new
residual, field correction and forward linear action each spend
the existing linear budget. GMRES scratch is reused. Every
accepted alternate has a velocity defect at most one epsilon
and must pass the original linear, nonlinear, projection and
physical endpoint checks. A failed search retains the original
line trial. Public tolerances and the kinetic ledger are unchanged.

On a three-node Float64 line, the inverse derivative has the
closed form (ρᵢ₋₁ − ρᵢ₊₁)/(√3 k). With a nonzero opening field
and hJ reaching 64 opening electric scales, bounded double-double
arithmetic certifies a rounding of each projected component.
Uncertain components keep the transform result. Current depends
on the raw current mean and the density difference. It can take
the other bracketing value when that agrees with the represented
field pair. The [independent projection test](onepair.jl) varies
the raw field separately from the current.

## Completions and accuracy

Run `python -B compare.py` for the [reduction](comparison.txt).

| Workload | Control | With separate directions |
| --- | ---: | ---: |
| Float32, three steps | 406/480 | 426/480 |
| Float64, three steps | 10/16 | 15/16 |
| Wider Float32, second interval | 4,255/5,400 | 4,476/5,400 |

The [original scan](scan0.txt) and [rerun](r360scan.txt) have
identical inputs. All previous successes remained successful.
The [history comparison](r363new.txt) checks fields, particles,
clock, kinetic change and work. Ten step digests changed in six
previously successful Float64 histories. The prior Float32 digests
matched. In the [old](r363before64.txt) and [new](r363after64.txt)
Float64 checks against the analytic midpoint equations, maximum
relative field error across the original completions remained
below 1.98 × 10⁻¹⁵. The additional completions were within
2.16 × 10⁻¹⁵. The largest difference from the exact projection
of represented inputs increased from 1.402 to 1.507 local spacings.

The [wider control](widebase.txt) and [candidate](wideproposal.txt)
matched on every original successful row including signed work
and counters. On the [221 additional successes](diffproposal.txt)
the 256-bit solution agreed in sign with all resolved impulses,
kinetic changes and particle work. The maximum velocity error
was 1.473 Float32 epsilons. Maximum relative field and work
errors were 6.21 × 10⁻⁷ and 5.08 × 10⁻⁷. The largest relative
kinetic change error was **18.42%**. In [row 3175](edge3175.txt)
the stored change was −1,442,432 versus −1,768,144 from the
midpoint solution. These accuracy figures apply only to the
gains. Existing weak responses can still lose kinetic work or
give its wrong sign.

## Remaining 55 refusals

For h = m 2ᵇ with odd m, any E + hJ in the observed binades lies
on a lattice of spacing min(ulp(E), 2ᵇ ulp(J)). The Float32
shortcut skips the optional search if the opening field misses
this lattice by more than the original tolerance. The
[bound and rollback test](boundsaudit.jl) checks 2,500 dyadic
cases against rationals and limited budgets on 96 trials.

The [local search](lattice7.jl) retained distinct represented
midpoints near each native resolved kick. The [results](r363check.txt)
give 24 Float32 cases with no admissible pair in the observed
binades. Another 28 Float32 and one Float64 case gave no reachable
scalar target in the neighborhood. Two Float32 runs with opposite
forcing policies reached scalar targets but missed the projected
field. The [interval check](proj37.jl) found a disjoint projected
row for all twelve candidate currents over the full allowed raw
field ranges. This excludes neither other binades nor larger
velocity neighborhoods.

## Reproduction and scope

Use the Windows Core Ultra 7 265K, Julia 1.13.5 with
`--startup-file=no --threads=1,0 --check-bounds=yes -O1`, one
BLAS and FFTW thread, FFTW.jl 1.10.0 and SpectralOperators 0.1.10.
The independent control was `2858d3e9`. Parent timing used
`0572a5b8` and `d4382fd7` plus this solver and test change.
Run from the root of each source tree with the project pointing
to that tree. Pass absolute paths to the drivers in this directory.
Use a single fresh writable directory for DIR.

1. Run [verify.jl](verify.jl) with `base DIR` on the control,
   then `candidate DIR` on the new tree. Run
   [compare64exact.jl](compare64exact.jl) with `old` and `new`
   respectively. Run [checks.jl](checks.jl) on the new tree.
2. Under [correction](../finite/velocity/response/correction/README.md)
   run `scan.jl` on both trees. Under `fixed/opposite` run
   `axial.jl DIR base` on the control and `nearest.jl DIR proposal`
   on the candidate. The three wider tables here are the generated
   TSV files with a txt extension. Run `weak.jl DIR/weak.tsv` on
   the candidate for the [960 native and 480 transverse cases](r360weak.txt).
3. The [serial run](r360full.txt) passed 4,490 checks. Select
   `utils/krylov_solvers models/implicit_em models/implicit_em_moments
   models/implicit_hybrid models/implicit_hybrid_solver models/implicit_yee_em
   models/implicit_yee_em_pec` with `test/runtests.jl`.
4. For MS-MPI with MPI.jl 0.20.29 use a private writable project
   with the test dependencies. Run `mpiexec -n N julia` with
   the same Julia flags, a 1,150 MB heap hint per rank and
   [mpi.jl](mpi.jl) followed by `TAG mpi/pencil_implicit_empic`.
   Logs are in the project directory. The [two](r360mpi2.txt),
   [four](r360mpi4.txt) and [eight](r360mpi8.txt) rank runs passed
   1,759, 3,315 and 6,427 rank-local assertions. These are CPU
   regressions. The alternate directions apply to serial Fourier
   solves only.

## Measured cost

The three warm [control](r363base.txt) and [candidate](r363new.txt)
runs had median totals 2.098 and 1.860 s, 741.47 and 767.71 MB,
and 13,585 and 14,147 residual evaluations. The candidate also
advanced 25 more third intervals. An earlier [same-process
comparison](verify.txt) gave 1.893 and 2.006 s. The
[wider control](r360old.txt) and [candidate](r360new.txt)
took 25.33 and 25.54 s with 6.544 and 6.799 GiB allocated.
These shared-host measurements do not establish a speedup.
