# Implicit electromagnetic PIC with quadratic and cubic clouds

The serial and CPU pencil solvers use the same shape at both charge
endpoints, for the midpoint current and for both gathers. The serial
[small-grid test](../../../test/models/implicit_em_shapes.jl) sums
the periodic images independently, including the two contributions
that share a node with PCS on three cells. It also tests signed
work, a centred Lorentz step, restart, and rejection of another
shape. The [serial run](r373cloud.txt) passed 264 assertions in
one, two and three dimensions, in Float32 and Float64.

The [pencil tests](../../../test/mpi/pencil_implicit_empic.jl)
exercise moving and fixed charges, direct and routed trials,
rank disagreement, failed solves and two process grids. The first
implementation passed [3,539](r373mpi2.txt), [6,235](r373mpi4.txt)
and [11,627](r373mpi8.txt) rank-local assertions in three dimensions
on two, four and eight ranks. These counts include CIC regressions.

| Shape | Serial schemas | Pencil schemas |
| --- | ---: | ---: |
| CIC | 1–8 | 1–4 |
| TSC | 9–16 | 5–8 |
| PCS | 17–24 | 9–12 |

The schemas preserve the previous CIC numbers and identify the shape
independently of the data. Configuration, mobility and solver policies
are checked again before publication.

## Repartition in fresh processes

[pencils.jl](pencils.jl) starts two species on rank zero. The
[two-rank writer](r381write2.txt) saves at times 3/8 and 1/2.
The [four-rank writer](r381write4.txt) changes the decomposition from
2 × 1 to 1 × 4 at 3/8 and saves its own continuation. A [new two-rank
reader](r381check2.txt) checks all six shape and precision combinations.
Each rank passed 3,246 checks. Matching-layout continuation agreed
bitwise, including the report. After repartition and a further step
of 1/16, the largest absolute grid and particle differences were
4.471 × 10⁻⁸ and 1.491 × 10⁻⁸ in Float32, and 2.159 × 10⁻¹⁴ and
1.444 × 10⁻¹⁴ in Float64. The component residual, constraint and
energy checks apply independently.

Use Julia 1.13.5 on Windows with MS-MPI, MPI.jl 0.20.29,
`--startup-file=no --threads=1,0 --check-bounds=yes -O1` and one
BLAS thread. The first implementation ran on `acb89146` with
the shape changes. Run `test/runtests.jl models/implicit_em_shapes`
from the checkout. Launch [the rank driver](../implicit_dc_2026_12_28/beams/mpi.jl)
in a writable test project with `TAG mpi/pencil_implicit_empic` on
2, 4 and 8 ranks using `mpiexec -n N`. For the changed-rank tests
use a fresh directory DIR. Run the pencil driver with `write DIR`
on two and then four ranks, followed by `check DIR` on two fresh
ranks. All ranks ran on one CPU host. The writer logs record setup
and advancement. The reader performs the assertions.

The [range follow-up](range/README.md) repeats these histories
after addressing tiny gathers and collective retry. It also checks
the time orders of an independent circular wave on all four layouts.
