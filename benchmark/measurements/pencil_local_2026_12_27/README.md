# Storage and timing for pencil particle stencils

This comparison starts at [the endpoint ownership change](../pencil_owned_2026_12_27/README.md),
commit `0b9ef31349da50aad8bec532bfe5f0c47460e1cd`. It tests the next
change in `ext/pencil_particles.jl` on the same source tree. Two local
Microsoft MPI 10.1.12498.52 ranks ran on an Intel Core Ultra 7 265K under
Windows 11. Each used one Julia 1.13.5 thread and one BLAS thread, MPI.jl
0.20.29, PencilArrays 0.19.13, PencilFFTs 0.15.4 and SpectralOperators
0.1.10. The later four-rank tests ran against the working tree.

## Where the memory went

The baseline built bit masks and integer lookup tables as long as each
global mesh axis. The gather now stores slots only for the owned pencil
and its halo. It still requests the product of coordinates occupied on
the individual axes. A direct implicit CIC trial can reach one extra
cell below an owned pencil. The folded x boundary clamps the halo at
the physical ends. A periodic axis thinner than the halo has one slot
per distinct node.

For moments the code computes an index by subtracting the start of the
local block and wrapping once. The owned rows are a view of that block,
including when the pencil permutes its storage axes. This removes the
duplicate dense array and the preliminary particle traversal. Distant
hits retain one sum per node and the same 512-term block arithmetic.
The exact fallback for uncertified rounding is unchanged. A sparsely
occupied pencil still allocates its local moment block and halo. The
measurements below include a stationary background in every cell.

[The index experiment](maps.jl) holds a synthetic 16 × 16 × 16
pencil at the periodic y seam and grows the global y extent. The test
uses the anchored PCS stencil with folded x. It checks all 19 y
coordinates and their inverse slots without allocating a global field.
The stored size is `Base.summarysize` of the returned block. Allocated
bytes are the median of seven constructions. The [baseline](maps-before.txt)
and [candidate](maps-after.txt) logs also include microseconds per call.

| Global y extent | y slots before → after | Stored bytes before → after | Allocated bytes before → after |
| ---: | ---: | ---: | ---: |
| 256 | 256 → 19 | 3,024 → 1,248 | 3,447 → 1,472 |
| 4,096 | 4,096 → 19 | 33,744 → 1,248 | 34,631 → 1,472 |
| 65,536 | 65,536 → 19 | 525,264 → 1,248 | 533,854 → 1,472 |
| 1,048,576 | 1,048,576 → 19 | 8,389,584 → 1,248 | 8,521,038 → 1,472 |

The first version (`v1.*.txt`) retained a nested loop written with
`foreach` in the gather. In the large stationary case the new index data
raised the isolated gather from 2,958,291 to 4,039,539 allocated bytes
and the full step from 11,101,766 to 12,034,513 bytes. That version was
discarded. The adopted code specializes the particle loop separately,
uses typed reply vectors after validating the message and allocates
the response to its exact length. It reuses the canonical vector gather.

## Independent launches

[The driver](run.jl) uses the previous periodic Float64 fixture on
8 × 24 × 8 and 16 × 32 × 16 unit meshes with a (2, 1) process grid.
Each rank owns 768 or 4,096 stationary ions. The crossing cases add one
ion for each global y row on each rank, plus two on rank zero. The
magnetic CIC case keeps one period of the transverse sine wave. The
input, mode and diagnostics otherwise follow the [original experiment](../pencil_owned_2026_12_27/README.md).

For each step the initial particles and field are restored outside the
measurement. After a warmup, a barrier precedes each of 21 samples.
Each value below is the median across trials of the maximum rank
measurement. Elapsed time and Julia heap allocations are reduced
separately. The raw files `small0.*.txt`, `small2.*.txt`, `large0.*.txt`
and `v2.*.txt` contain the individual observations in (milliseconds, bytes)
pairs, including five samples each of initialization with a particle
copy, diagnostics, save and load. The suffix after the dot is the MPI
rank. The two small-grid launches also loaded `Profile` and sampled
allocations after all timings and request observations.

| Grid | Step | ms before → after | Allocated bytes before → after |
| --- | --- | ---: | ---: |
| Small | Stationary CIC | 3.1086 → 4.4824 | 3,239,660 → 2,104,343 |
| Small | Crossing CIC | 3.8152 → 3.0165 | 3,472,448 → 2,277,069 |
| Small | Crossing TSC | 4.2107 → 4.4156 | 3,135,588 → 2,533,169 |
| Small | Crossing PCS | 7.7103 → 10.3546 | 3,752,951 → 3,150,484 |
| Small | Crossing CIC with B | 7.7751 → 8.7568 | 6,912,167 → 5,716,804 |
| Large | Stationary CIC | 13.7942 → 13.2953 | 11,101,766 → 5,206,611 |
| Large | Crossing CIC | 16.6798 → 12.5746 | 11,976,794 → 6,046,103 |
| Large | Crossing TSC | 19.6381 → 15.5444 | 9,679,894 → 7,026,485 |
| Large | Crossing PCS | 44.5811 → 35.8915 | 11,442,425 → 8,789,016 |
| Large | Crossing CIC with B | 51.2919 → 37.0600 | 30,815,103 → 24,884,428 |

The isolated large stationary CIC gather took 1.840 → 0.795 ms and
2,958,291 → 625,564 bytes. Its four-component moment calculation took
2.074 → 1.085 ms and 1,200,918 → 773,263 bytes. The largest cumulative
process high water marks including compilation and checkpoint work
were 1,182,347,264 → 1,187,782,656 bytes on the small problem and
1,599,160,320 → 1,601,335,296 on the large one. The lower per-step
allocation totals did not translate into lower measured process peaks.

## Why the stationary control needs a paired run

The host had other work in flight. Independent runs showed reversals in
the small-grid timings, including unchanged diagnostics at 0.258 → 0.931 ms
for stationary CIC. Small-grid TSC restore also rose from 3.029 to
6.224 ms. Independent launches alone cannot distinguish scheduling
effects from a change to the step.

[The paired driver](paired.jl) loads the earlier bare hybrid methods
directly from Git into a disposable Julia process. It keeps three Julia
world ages and selects the methods with `Base.invoke_in_world`. The
original column uses the exercised methods from `9587b74b`, before the
endpoint change. The middle column uses `0b9ef313`. The final column
uses the local stencil code. All three share the same grid, FFT plans
and MPI processes. Separate models start from identical particles and
fields. Each version gets three warmups. All six permutations of the
execution order run ten times. The driver compares every local field
and particle signature after each triplet with its warmup signature
and checks agreement between the three versions.

The first three timing columns are medians over 60 steps. The ratio
takes the median of the 60 individual candidate/baseline time ratios.
The last column counts trials with a shorter candidate time. As above,
each time is the maximum of the two ranks.

| Grid | Step | Original ms | Endpoint ownership ms | Local maps ms | Local / endpoint | Faster out of 60 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Small | Stationary CIC | 3.424 | 3.357 | 3.181 | 0.912 | 41 |
| Small | Crossing CIC | 4.151 | 3.551 | 3.162 | 0.905 | 50 |
| Small | Crossing PCS | 7.698 | 7.353 | 7.152 | 0.961 | 47 |
| Large | Stationary CIC | 18.399 | 17.687 | 15.610 | 0.854 | 37 |
| Large | Crossing CIC | 22.272 | 17.086 | 13.671 | 0.801 | 45 |
| Large | Crossing PCS | 39.844 | 39.908 | 39.581 | 0.987 | 35 |

The files `paired.*.txt` and `pairedLarge.*.txt` retain all measurements.
The stationary endpoint change alone had a median paired time ratio
of 1.005 against the original on the small grid and 1.055 on the larger
one. The earlier isolated stationary slowdown did not recur at that
magnitude in this comparison. The allocation decrease persisted in all
six paired cases. These observations cannot attribute the previous
timing variation to a single cause or establish a general speedup.

## Correctness and limits

On both grids, all five before and after profiles had identical SHA-256
signatures on each rank after the first step and after the next half-unit
step. Signatures include physical fields and particle positions,
velocities, IDs, weights and tags. Each checkpoint restored the original
signature, and its continuation matched the uninterrupted run. Both
ranks also recorded identical counts of remote field requests before
and after, 64 and 256 nodes for CIC on the small and large grids,
192 and 768 for TSC and PCS.

The [four-rank run](four-rank.txt) read both small-grid checkpoint sets
from fresh processes on a (1, 4) partition. All four profiles agreed
at restore and after another step, including clocks, IDs and weights.
The eleven focused MPI suites passed 2,842 assertions with bounds
checks enabled. The additional tests enumerate wrapped and clamped
support, singleton axes, aliases on thin pencils and the sparse
implicit gather on a 64-cell y axis.

These are local stencil and CPU measurements. They leave multi-node
scaling, the full G9 performance review, separate electromagnetic costs
and hardware execution open. The [preceding Windows symlink failure](../pencil_owned_2026_12_27/blocked-checkpoint.txt)
in the checkpoint corruption suite remains outside the focused runs.

## Reproduction

From this directory, use two projects with matching dependencies and
package trees for `0b9ef313` and the candidate. Set BLAS and OpenMP
threads to one and use a new shared directory for `OUTPUT`. Use Julia
1.13.5 with `--startup-file=no --threads=1 --compiled-modules=existing`
for every process. The paired driver reads the original methods from
Git and requires both historical commits in the local repository.

```text
julia -O1 --project=BASE maps.jl
julia -O1 --project=CANDIDATE maps.jl
mpiexec -n 2 julia -O1 --project=BASE run.jl OUTPUT small0
mpiexec -n 2 julia -O1 --project=CANDIDATE run.jl OUTPUT small2
mpiexec -n 2 julia -O1 --project=BASE run.jl OUTPUT large0 large
mpiexec -n 2 julia -O1 --project=CANDIDATE run.jl OUTPUT v2 large
mpiexec -n 2 julia -O1 --project=CANDIDATE paired.jl OUTPUT paired
mpiexec -n 2 julia -O1 --project=CANDIDATE paired.jl OUTPUT pairedLarge large
mpiexec -n 4 julia -O0 --check-bounds=yes --project=CANDIDATE ../pencil_owned_2026_12_27/replay.jl OUTPUT small0 small2
```
