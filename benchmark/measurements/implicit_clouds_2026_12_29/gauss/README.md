# A longitudinal pulse on a constant field

For unit spacing and odd n, a single-node perturbation δ has peak
derivative |δ| π / [n sin(π/n)]. A constant has zero derivative.
The tests evaluate the pulse formula with BigFloat and keep the
original 256 ε Gauss bound. The [plan](plan.md) isolates this change
from the earlier [curl correction](../curl/README.md).

| Check | Control | Centered divergence |
| --- | --- | --- |
| Serial on 7 and 17 cells | [All 12 admitted](r415old.txt), including four defects 1.257–1.293 times the limit | [Eight valid, four rejected](r415fixed.txt) |
| Two-rank pulses on 7 and 11 cells | [Ten above the limit admitted](r415oldmpiboundary.txt) | [All ten rejected](r415newmpiboundary.txt) |
| Constant fields, both precisions and all axes | [64 false refusals in 144 serial and distributed cases](r415oldgauss.txt) | [144 exact zeros](r415newgauss.txt) |

The controls exit on a failed assertion. For the two-rank searches
`peak` is the unshifted derivative used to identify a challenge.
The actual solver decision appears under `admitted`. The corrected
version subtracts a global maximum in scratch only for a nearly uniform
component. The stored E, B and J are unchanged.

[Restore, rollback and derivative checks](r415rollback.txt) passed
24 file, 216 subtraction and 72 independent E, B and J assertions.
Failed saves preserved the previous file. [Serial tests](r415cpu.txt)
passed 2,428 checks. The MPI suite passed 3,899 on [two](r415mpi2.txt),
6,955 on [four](r415mpi4.txt) and 13,067 on [eight](r415mpi8.txt)
local ranks, plus 1,309 explicit EM checks on four. Counts sum the
individual rank outputs. The largest rank peak was 1,495,052,288 bytes.

## Cost

The [control](r426waveA.txt) and [candidate](r426waveB.txt) charged
wave passed 69 checks per rank. With six alternating measurements
per build the median step took 38.40 → 39.24 ms. Allocation rose
from 20.624 to 20.639 MB per step. Median diagnostic time rose from
1.901 to 2.034 ms. No individual or median ratio exceeded 1.5 in
the [comparison](comparison.txt). The added collective reduces 12
bounds for static constraints and 18 for positive intervals. Multi-node
latency remains unmeasured.

## Reproduction

Use the [same Julia 1.13.5 and local MS-MPI options](../curl/README.md).
The control used `950be543` plus the curl correction. The candidate used
`58ac6c6d` with both changes. From each checkout run the scripts by
absolute path in its own test environment.

1. Run [boundary.jl](boundary.jl) in serial and [gauss.jl](gauss.jl)
   and [mpiboundary.jl](mpiboundary.jl) with two ranks. On the candidate
   also run [restoreafter.jl](restoreafter.jl) in serial.
2. Run the implicit model, moment and shape tests and Krylov tests.
   Use [suite.jl](suite.jl) for `mpi/pencil_implicit_empic` on two,
   four and eight ranks. Append `mpi/pencil_empic` on four.
3. Run the two-rank wave benchmark simultaneously in the two checkouts
   with roles A and B and a fresh shared directory. Use
   [compare.py](compare.py) to reduce the saved logs.
