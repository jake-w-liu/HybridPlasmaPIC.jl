# Finite particle weights at CIC nodes

The charge in this three-plane example grows with the weight W.
The kick is small because the mass is 4096W. At W = 128 the last
assembled Float32 directional perturbation changed from three velocity
spacings to two during vacuum refinement. A single rounded velocity can
then control the field residual. A [direct probe](phys165.txt) moved a
weak velocity direction from three to 54 spacings using a bounded increase
in the forward step.

## Results

The before runs used the single vacuum correction of 34eb7b29 with the
pencil projection changes. The repeat used the new refinement in an
archive of 916c16b1. Julia 1.13.5 used one Julia, FFTW and OpenBLAS
thread per process on Windows with MS-MPI. All limits were unchanged.

| Experiment | Earlier accepted | Revised accepted | Previously accepted cases with changed printed results or counters |
| --- | ---: | ---: | ---: |
| Cube, serial | [56/90](base-0.txt) | [90/90](single-0.txt) | 0 |
| Cube, two ranks | [56/90](mpi-prior-0.txt) | [90/90](double-0.txt) | 2 |
| Rectangular, serial | [96/144](extbase-0.txt) | [144/144](single-rect-0.txt) | 13 |
| Rectangular, two ranks | [46/72](mpi-extprior-0.txt) | [72/72](double-rect-0.txt) | 10 |

The cubes use W = 32 through 512 by powers of two, all three axes,
all cyclic shifts and both precisions. At 128 and 256 alone the number
of successes rose from 15 to 36 in serial and from 13 to 36 on two
ranks. The largest reported electric residual was 123 eps against the
unchanged 128 eps limit. Rectangles used both forcing policies with
probe shrinking disabled. Serial cases use axes of length 3, 5 and 5
in all orientations with W from 32 through 256. Distributed cases used
5 by 5 by 3, both pencil layouts and W from 64 through 256.

A [smooth BigFloat solution](reference.jl) omits the rounding of velocity
means, periodic positions and deposition. Field differences from that
solution reached 456 eps in serial and 4,302 eps on two ranks for the
W = 128 and 256 cubes. The [separate check](physical.jl) uses the actual
represented charge and direct inversion of the derivative. Across 36 serial
solutions its largest errors in eps were 0.217 for corrected current,
66.19 for electric field, 66.5 for the Ampere equation and 1.25 for
the kick. A zero line budget still prevented publication.

[At W = 4096](single-high-0.txt) 14 of 18 serial cases converged. The
three Float32 unshifted cases failed the linear check and one shifted
Float64 case reached the backtracking limit. [The bounded correction](weighted/README.md) subsequently resolved these four cases.
The [one-rank](single-limits-0.txt) and [two-rank](double-limits-0.txt)
distributed iteration scans include deliberate budget exhaustion. Each
accepted 16 of 28. Failed steps retained their opening clock and report.

## Reproduction

Copy the drivers to a disposable folder. Run from the repository root with
`--startup-file=no --threads=1,0 -O1 --heap-size-hint=1G --check-bounds=yes`
using a test environment with MPI, PencilArrays, PencilFFTs and FFTW.
The command arguments below follow the Julia options.

* [study.jl single](stream165.txt) and [study.jl double](mpi165stream.txt)
  with two ranks for the latter. The tables retain the rank zero log,
  renaming .log to .txt.
* [physical.jl](phys165.txt) and
  [suite.jl models/implicit_ integrators/implicit_clock](sh165suite.txt)
  with 3,626 package checks including the other two shared Newton solvers.
* Run `mpi-suite.jl check mpi/pencil_implicit_empic` under mpiexec on
  [two](mpi2.txt), [four](mpi4.txt) and [eight](mpi8.txt) ranks.
  The totals of rank-local assertions were 1,539, 2,875 and 5,547.
  The driver writes a log per rank beside the active project. The
  [earlier controls](unshifted/) used the same solver with the
  unshifted W = 128 and 256 cases before adding both other shifts.
