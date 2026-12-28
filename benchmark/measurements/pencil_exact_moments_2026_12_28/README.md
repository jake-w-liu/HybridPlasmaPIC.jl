# Exact replay of distributed moments and continuity

The stencil reduction groups all contributions to one node on the
rank that owns it. Previously each rank formed rational numbers before
exchanging its sums, even though each partial sum was already an exact
integer times a power of two. Each packet now retains those two parts.
The receiving rank aligns the exponents and adds the integers. Each
integer used as scratch belongs to one entry in one packet.

For a zero background, the final division reuses one prepared inverse
volume. Uncertain rounding falls back to exact arithmetic. With a
nonzero background the combined rational expression is still rounded
once. The separate continuity change at `a2779f55` avoids constructing
exact residuals only for entries strictly below an established bound.

## Matched wave results

A uses the solver at `2178f73e`. B includes **both** the new reduction
and the continuity change. Both ran the same [benchmark](bench.jl)
with a 9³ pencil mesh, one mobile population, one immobile population,
729 particles each, one Julia thread and one BLAS thread per process.
The comparison used MS-MPI on one Windows workstation. Layouts were
run separately in the order B2, A2, A4, B4, B8, A8. Times include
particle migration and the nonlinear solve. Setup and the separate
diagnostic call are excluded.

| Ranks | Before ms | After ms | Before MB | After MB | Allocation decrease |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 57.55 | 46.06 | 26.54 | 19.40 | 26.9% |
| 4 | 50.43 | 35.68 | 21.35 | 16.74 | 21.6% |
| 8 | 70.27 | 39.13 | 19.08 | 15.74 | 17.5% |

Each row gives the median of five warmed trials, each eight steps of
size 1/8. Each trial uses the largest rank time and largest allocated
byte count per step, taken separately. MB is decimal. In isolation,
the largest two-rank charge deposit fell from 803,373 to 278,759 bytes.
The corresponding continuity and field constraints fell from 519,296
to 57,448 bytes. The current measurement changed by 48 bytes.
[All ranges and isolated operations](results.txt) include allocation
costs that remain in each nonlinear residual. Concurrent workstation
load varies. The separate timings give no multi-node scaling result.

For each layout [the comparison](compare.py) requires identical errors,
energy drift, convergence orders and per-rank state hashes between A
and B. The hashes cover the field and particle arrays plus the printed
solver report and diagnostics at each of eight steps. All 112 matched.
The continuum orders for the electric and magnetic fields and particle
velocity stayed between 1.890 and 1.971.

## Independent and failure tests

- The [serial arithmetic oracle](oracle_serial.jl) compares the maximum
  continuity defect with exact rational arithmetic. It passed 9,220
  [checks](mo188arithmetic.txt).
- On two ranks, [an independent tensor stencil](oracle_mpi.jl) combines
  a complete rational sum with a 4,096-bit conversion. Both process-grid
  orientations, Float32 and Float64, CIC, TSC and PCS and two replays
  passed [192 rank-local checks](mo188oracle_mpi.txt).
- When one owner overflows, [both ranks reject, release the solver and
  retry](retry.jl). The [36 rank-local checks](mo188retry.txt) cover
  both precisions and compare state digests before retry.
- The distributed implicit suite includes opposite rounding ties and
  exact cancellation across end pencils. It passed [1,651](mpi2.txt),
  [3,099](mpi4.txt) and [5,995](mpi8.txt) rank-local assertions on
  two, four and eight ranks.

## Reproduction

From each source root use Julia 1.13.5 and a project with the local
package, MPI, PencilArrays and PencilFFTs. Set `OPENBLAS_NUM_THREADS=1`
and use an absolute path `d` to this folder. Use one process per rank.

    mpiexec -n 2 julia --startup-file=no --threads=1,0 -O1 --heap-size-hint=1G --check-bounds=yes --project="$project" "$d/bench.jl" cost

Repeat with 4 and 8 ranks. In a copy of this directory store the six
logs as `mo188A2.txt` through `mo188B8.txt`, appending each actual exit
code as in the checked-in logs. Run `python -B compare.py`. For the
two-rank controls use the same options with `oracle_mpi.jl` or `retry.jl`
in place of `bench.jl cost`. Run `oracle_serial.jl` outside MPI.
