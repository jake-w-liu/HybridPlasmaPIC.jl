# Periodic Yee charge reconstruction at checkpoint boundaries

The earlier [resident measurements](../README.md) exposed high host
allocation in Float32 batch restore. Each additional term used a mutable
arbitrary precision sum. Each bound also used rational arithmetic, even
for a small, closely spaced population.

The [new accumulator](../../../../ext/cuda_yee_em/charge_replay.jl) keeps
an exact signed integer and a power of two per touched node. Promotion to
the original arbitrary precision calculation is local to one node of one
population. The extra temporary array costs 32 bytes per grid point here.
No particle ordering or restart field changed.

## Correctness

The [independent calculation](reference.jl) builds the sums and endpoints
with exact rational arithmetic and rounds through 3,072-bit BigFloat. Both
endpoints agreed in [40,000 trials](r476intervals6.txt), including 11,326
promotions, cancellation, subnormal endpoints and overflow.

The [registered controls](../../../../test/device/cuda_yee_charge_bounds.jl)
include physical two-cell deposits and corrupted charge. They passed 390
assertions each on [6.4.1](r474bounds641.txt) and [6.6.0](r474bounds6.txt).
The periodic Yee selection including those controls passed 4,852 each on
[6.4.1](r474yee641.txt) and [6.6.0](r474yee6.txt).

## Cost on the NVIDIA RTX PRO 4000 Blackwell

[Eleven warm samples per operation](results.txt) follow nine physical
steps with four particles per cell, TSC, two subcycles and longitudinal
correction. The replay row measures only the host check of stored charge.
Save and load include device access and file I/O. Each sample sequence
must preserve the exact host snapshot. The table uses Float32 batch
records at 4,096 cells with the same initial offset in each cell.

| Operation | Prior ms | Revised ms | Prior allocated bytes | Revised allocated bytes |
|---|---:|---:|---:|---:|
| Charge replay | 27.9625 | 2.7059 | 29,619,326 | 779,212 |
| Save raw | 112.9520 | 32.3193 | 46,555,207 | 3,290,772 |
| Load raw | 97.9480 | 17.9159 | 46,548,956 | 3,284,537 |
| Save archive | 117.6276 | 41.8339 | 52,578,071 | 9,312,596 |
| Load archive | 99.5931 | 22.3660 | 48,196,819 | 4,930,304 |

With varied offsets, the same raw load fell from 109.5118 to 15.4134 ms.
The two revised raw loads took 1.85 and 1.49 times their Float64 batch
counterparts. The older Float64 batch schema supplies only the closing
positions. Float32 batch checks both ends. Per-particle records in both
precisions include both ends.

Across the two meshes, two precisions, two policies and two offset
distributions on CUDA.jl 6.6.0, all 80 median allocated byte counts
decreased. Four of the 80 median times increased by up to 6.0%, all
Float64 batch writes at 257 cells. Raw and archive sizes matched in all
16 pairs. The two revisions ran in separate processes on a shared machine.
These medians describe this workload. They do not establish a general
speedup or a change in the cost of stepping.

## Reproduction

Use the [project setup](../initial/README.md) with Julia 1.13.5, a single
compute and BLAS thread, outside MPI. From each project root run
[cost.jl](cost.jl) by absolute path with `--startup-file=no --threads=1,0
--compiled-modules=existing -O1 --check-bounds=yes --heap-size-hint=1G`.
The [prior run](r473charge6.txt) used the periodic Yee sources at
`ca71292d`. The [revised run](r474charge6.txt) used `ff94f238` plus the
accumulator change. [6.4.1](r474charge641.txt) is an additional revised
run. Run [reference.jl](reference.jl) the same way and use
`test/runtests.jl device/cuda_yee_` for the registered selection.
Use Python 3 with [reduce.py](reduce.py) to regenerate the table of
medians from the three logs. Paths in logs are normalized.
