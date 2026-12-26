# Starting positions and Boris allocations

Windows 11, Core Ultra 7 265K, Julia 1.13.5, two Julia threads, one
BLAS thread and bounds checks enabled. Both projects used local archives
of HybridPlasmaPIC. The prior source used `dbd33219` plus the slab pair
inference fix in `06367ba8`. The candidate used `06367ba8` with only the
count constructor and its tests changed. The intervening dielectric
reference files do not participate in the push.

[Before the change](bprior.txt), the 3D count constructor left the
position arrays uninitialized. Of 50,000 Float32 populations with 100
particles, 2,064 started at the origin. In 22 cases the pushes allocated
memory. Replacing positions with the original contents reproduced the
allocation counts in **all 22** cases. Starting those same pushes at
zero eliminated the allocations. The first example had a maximum
absolute coordinate of 1.888 × 10³⁸ and used 2,528 and 5,056 bytes for
uniform and gathered fields. The test exercises the drift range checks
as well as the rotation. BigFloat positions were unassigned even before
the first drift.

[After the change](bnew.txt), all 200,000 populations across both
precisions and counts started at the origin and all measured pushes
allocated zero bytes. [The particle tests](btests.txt) passed 27,565
assertions. The allocation test and its threshold are unchanged.
Neither of the two intermittent CI failures preserved coordinates for
a bitwise reproduction.

## Construction cost at 131,072 particles

Medians in milliseconds after warmup, with a full collection before
each timed call. Construction alone uses 11 samples. It omitted position
initialization in the old implementation. The [prior](binitprior.txt)
and [current](binitnew.txt) matched cases use 17 samples and return
identical initial conditions. The lattice replaces all three coordinates.

| Precision | Setup | Prior | Initialized constructor |
| --- | --- | ---: | ---: |
| Float32 | Construction alone | 0.514 | 1.377 |
| Float32 | All at origin | 1.154 | 1.116 |
| Float32 | 64 × 64 × 32 lattice | 1.257 | 1.358 |
| Float64 | Construction alone | 1.504 | 2.220 |
| Float64 | All at origin | 1.984 | 2.007 |
| Float64 | 64 × 64 × 32 lattice | 1.945 | 2.251 |

The additional writes cost time when loading over the coordinates.
Matched allocations differed by at most 32 bytes per population.
This is a local measurement on a shared workstation.

Run from this directory with each project activated. Pass `prior` only
to the old implementation. Allocator contents vary between runs.

```sh
julia --startup-file=no --threads=2 --check-bounds=yes probe.jl prior
julia --startup-file=no --threads=2 --check-bounds=yes matched.jl prior
julia --startup-file=no --threads=2 --check-bounds=yes probe.jl
julia --startup-file=no --threads=2 --check-bounds=yes matched.jl
```
