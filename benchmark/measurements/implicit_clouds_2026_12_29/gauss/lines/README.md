# Parallel lines in the implicit electromagnetic constraints

The longitudinal derivative of a component can be evaluated after
subtracting a different constant on each line parallel to its axis.
For an odd line of length n, a single pulse of height δ at unit spacing
has peak derivative |δ| π/(n sin(π/n)). The level on a neighboring
line does not enter this expression.

[The independent comparison](compare.jl) uses seven levels, three
transverse backgrounds, two signs, two locations, three pulse heights,
all three axes, two odd lengths and both storage precisions. On two
Microsoft MPI ranks the [previous solver](r500base.txt) accepted 61
over-limit fields and refused 212 admissible ones in 3,024 decisions.
A net count alone hides errors in opposite directions.

The solver now subtracts the maximum of each nearly uniform line
in scratch before taking its derivative. Where a line crosses ranks,
all its owners use the same bounds. A neutral electric seed that
is exactly constant along each derivative line already satisfies
Gauss's law and bypasses the initial projection. A rank-local test
alone would miss a jump at an ownership seam.

## Evidence

- [The two-rank checks](r501cross.txt) passed all 3,024 comparisons
  including 1,008 refusals. All twelve transverse initializations
  returned zero Gauss error. Each rank passed 26 checks including
  [damaged checkpoints](replay.jl), repartition and rollback. The
  [coupled gyromotion](kinetic.jl) compared fields, velocities,
  positions and signed work with a rational midpoint solution.
  The two ranks passed 11,010 and 7,410 checks.
- [Independent serial checks](serial.jl) passed 3,810 assertions
  on [Julia 1.13.5](r491serial.txt) and [1.13.6](r502serial.txt).
  They include separate E, B and J perturbations. The latter run
  also included the subsequent distributed schedule extension.
- The [serial regression selection](r491suite.txt) passed 2,461
  assertions. Before scratch reuse the [two-rank package suite](r496r2.txt)
  passed 2,257 and 1,678 assertions. Further positive-interval
  projections require separate checks.

## Cost of computing extrema

[Seven batches](cost.jl) of twelve warm evaluations measure the
maximum rank time and bytes per evaluation, followed by a median
over batches. On each split axis the [first correction](intermediate-cost.txt)
allocated a buffer proportional to the transverse area. The revised
version uses two disjoint probe vectors while no Jacobian action
is active. Each vector has at least six entries per local cell.
Even a one-cell slice fits two bounds for each of E, B and J.

| Cells | Earlier bytes | First correction | Reused storage | Earlier ms | First ms | Reused ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 9³ | 111,112 | 141,000 | 138,136 | 0.212 | 0.237 | 0.214 |
| 25³ | 111,160 | 167,159 | 138,184 | 2.692 | 2.690 | 2.526 |

The additional 27,024 bytes over the earlier path persisted at both
sizes. Time on this shared machine varied across batches.

## Reproduction

Use Julia 1.13.5 with one BLAS thread and
`--startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes`.
Use absolute driver paths from the checkout root. For MPI launch
two Julia processes in the MPI test environment. Run compare.jl at
`89b9bb11` and [complete.jl](complete.jl) with argument `check`
after the change. Run serial.jl with `check` without MPI. The
test selectors are `models/implicit_em integrators/implicit_clock`
and `mpi/pencil_implicit_empic` respectively. The source trees
include independent work on other solvers. Local paths in the
records are normalized.
