# Endpoint ownership and distant particle moments

A long drift used to make each hybrid predictor fetch all six components of
the global electric and magnetic fields. The opening rank still owned the
ions when it computed the endpoint stencil. On this fixture their endpoints
reach every y pencil, even though the extra ions lie on one line.

The candidate moves private ions to the endpoint owner before predicting
velocities. The opening rank still deposits the midpoint moments. When the
product of marked axes would exceed the dense block limit on any axis, it
uses the owned stencil block and one sum per distant node hit. The bound on
each dense axis is its local length plus three cells for CIC or five for
TSC and PCS. There are still global-length coordinate maps for individual
axes. Long flights can send particles and moments to any rank, and a
stencil can span an entire thin axis.

## Measured requests

Each rank owns 768 of 1,536 grid points. The observer records the actual
requested node lists and the dense block size after the timing runs. Both
ranks gave the same counts. The payload column counts six Float64 values
per remote node at the endpoint, excluding requests, serialization and
transport overhead.

| Shape | Opening remote nodes on both versions | Endpoint remote nodes, old → new | Endpoint dense nodes, old → new | Endpoint field bytes per rank, old → new |
| --- | ---: | ---: | ---: | ---: |
| CIC | 64 | 768 → 64 | 1,536 → 832 | 36,864 → 3,072 |
| TSC | 192 | 768 → 192 | 1,536 → 960 | 36,864 → 9,216 |
| PCS | 192 | 768 → 192 | 1,536 → 960 | 36,864 → 9,216 |

## Cost

The host ran Windows 11 on an Intel Core Ultra 7 265K. Two local Microsoft
MPI 10.1.12498.52 ranks used Julia 1.13.5 with one Julia and one BLAS
thread each, MPI.jl 0.20.29, PencilArrays 0.19.13, PencilFFTs 0.15.4 and
SpectralOperators 0.1.10. The baseline was
`9587b74bedb975d264fc5c6884d7b92f3ed6ab88`. The candidate used the
same source and dependencies with the edits to `ext/pencil_hybrid.jl`,
`ext/pencil_collisional_hybrid.jl` and `ext/pencil_particles.jl`.

The periodic Float64 grid has 8 × 24 × 8 unit cells and a (2, 1) process
grid. Each cell starts with a stationary unit ion. The electron temperature
is zero, the density floor is 1/4, and ion charge, mass and step size are
one. Each crossing case adds 24 ions of weight 1/8 to each rank at its
first y cell, with x = z = 1.5. The y velocities place one midpoint on
each y row. Two additional ions leave rank zero, forcing a change in
local counts from 794 and 792 to 792 and 794. The last case starts with
a solenoidal field `Bx = sinpi((j - 1) / 12) / 1024` on y row j. All
other cases start with zero field.

Each row reports the median of 21 steps from a restored initial state.
After one warmup, each trial starts with a barrier. The two columns take
the maximum over ranks separately for each trial before taking the
median. Allocation is the cumulative number of Julia heap bytes from
`@timed` in that step. The largest process high water marks, including
compilation and checkpoint work, were 1,219,510,272 and 1,193,238,528 bytes.

| Case | Step ms, baseline → candidate | Allocated bytes, baseline → candidate |
| --- | ---: | ---: |
| Stationary CIC | 3.7242 → 3.9908 | 3,239,404 → 3,239,660 |
| Crossing CIC | 5.9035 → 3.9326 | 4,925,050 → 3,472,528 |
| Crossing TSC | 6.7576 → 7.2628 | 4,347,115 → 3,135,572 |
| Crossing PCS | 11.9864 → 7.6284 | 5,111,664 → 3,752,919 |
| Crossing CIC with B | 8.6057 → 11.2273 | 8,635,719 → 6,912,279 |

The rank files `b21.*.txt` and `c21.*.txt` include every trial in
(milliseconds, bytes) pairs. They also include five trials each of
initialization with a particle copy, diagnostics, checkpoint save and
load after two warmups. Both improvements and slowdowns were observed.
Stationary and crossing CIC initialization rose from 0.815 to 1.730 ms
and 0.640 to 1.853 ms, PCS diagnostics from 0.305 to 2.175 ms and TSC
load from 3.636 to 5.594 ms.

A second pair ran the packaged driver in reverse order, candidate
(`r21.*.txt`) then baseline (`p21.*.txt`). It reproduced every digest and
request count. The largest process high water marks in this pair were
1,186,500,608 bytes for the baseline and 1,163,841,536 for the candidate.

| Case | Step ms, baseline → candidate | Allocated bytes, baseline → candidate |
| --- | ---: | ---: |
| Stationary CIC | 4.0207 → 5.1940 | 3,239,468 → 3,239,660 |
| Crossing CIC | 4.5016 → 5.5046 | 4,925,034 → 3,472,464 |
| Crossing TSC | 8.3417 → 5.3511 | 4,347,131 → 3,135,540 |
| Crossing PCS | 11.0532 → 10.0169 | 5,111,664 → 3,752,887 |
| Crossing CIC with B | 13.0792 → 11.1058 | 8,635,687 → 6,912,279 |

Both comparisons showed slower stationary CIC steps and lower allocations
in all crossing cases. Stationary CIC initialization also took longer in
the second pair, 0.788 to 1.358 ms. The host ran other jobs. These
measurements establish the change in request volume and show allocation
costs. Throughput, multi-node scaling, peak live model storage, device
paths and the cost of the electromagnetic solver remain unverified by
this fixture. P11 and the G9 performance review remain open.

An earlier five-step comparison (`before.*.txt`, `sparse.*.txt`) tried a
dictionary for every remote moment node. That version increased PCS
initialization allocations from 1,116,023 to 1,191,123 bytes and the
stationary CIC step from 3.232 to 5.139 ms. We discarded that version
and kept the short-drift dense path.

## Correctness and restart

All five profiles on both ranks had identical baseline and candidate
SHA-256 digests of local physical field arrays, positions, velocities,
weights, IDs and tags after the first step and after another half-unit
step. In each writer, the saved state and its continuation also matched
the uninterrupted run. The final magnetic CIC case reuses the checkpoint
directory of the zero-field crossing CIC case. This leaves four profiles
for fresh-process readers.

Two-rank readers checked the stored digests. Four-rank readers used
repartitioning on a (1, 4) process grid. Both readers compared the two
files on their own layout at restore and after one more step. Checks
cover fields, particles, species charge and mass, clocks and phase, and
each individual ID and its expected weight. Evolution across different
layouts can differ in rounding.

The four-rank regression in `test/mpi/pencil_hybrid.jl` also uses a 4 × 16 × 4
analytic beam. The [baseline failed the predictor ownership check](regression-before.txt)
on every rank. Rank zero retained 16 predictor rows while each new owner
had four particles. The regression also deposits 1,025 terms on one
distant node to check two full 512-term blocks and a remainder.

The [two-rank reader](replay-original.txt) passed. The [four-rank reader
and eleven focused MPI suites](focused-suite.txt) passed all four restored
profiles and 2,824 test assertions with bounds checks on. These suites
cover hybrid, its state and antennas, electrostatic and electromagnetic
PIC, the three collisional wrappers, implicit electromagnetic PIC, mixed
Hall PIC and rebalance. A [separate checkpoint suite](blocked-checkpoint.txt)
stopped at a Windows `EPERM` while creating a symbolic link in
`test/mpi/pencil_checkpoint.jl`. The nine earlier suites and 22 checkpoint
checks had passed at that point. The remaining file damage checks still
need a host with symlink privileges.

## Reproduction

Run from this directory with a new shared scratch path and matched Julia
environments pointing at the two package trees. The baseline and candidate
use the same MPI installation. Set the BLAS and OpenMP thread counts to
one. Replace the project paths and output directory in these commands.

```text
mpiexec -n 2 julia --startup-file=no --threads=1 --compiled-modules=existing -O1 --project=BASE run.jl OUTPUT b21
mpiexec -n 2 julia --startup-file=no --threads=1 --compiled-modules=existing -O1 --project=CANDIDATE run.jl OUTPUT c21
mpiexec -n 2 julia --startup-file=no --threads=1 --compiled-modules=existing -O0 --check-bounds=yes --project=CANDIDATE replay.jl OUTPUT b21 c21
mpiexec -n 4 julia --startup-file=no --threads=1 --compiled-modules=existing -O0 --check-bounds=yes --project=CANDIDATE replay.jl OUTPUT b21 c21
```

The observer in `run.jl` redefines the field gather only in its own
process after collecting every cost sample. It requires the existing
request-construction site. Use fresh processes for the readers.
