# Translating a tiny elastic impulse

A normal component just above the smallest normal velocity can still
be one subnormal quantum from its neighbour. Translating both incoming
velocities by that component preserves their difference. The addition
of a scaled impulse must still resolve which side of the midpoint is
closer. An error here can eliminate or create the relative energy for
the next reaction.

The [earlier calculation](coupling-before.txt) missed 492 of 1,728
Float32 vectors and 481 of 1,728 Float64 vectors in a sweep deliberately
near this decision. In single-target and cold-stream controls it missed
four births and created four extra births. The new calculation retains
the final addition residual and compares it with both distances to
the neighbouring midpoints. Uncertain components get a joint rounding.
The [first correction](coupling-after.txt) restored all eight decisions
and all 3,456 vectors.

In Float64 the bounded calculation now rescales tiny inputs by an exact
power of two to preserve the squares. It accepts an early result only
if undoing that scale is exact and the output is normal or zero. The
[scaled tests](scaled.txt) passed the same midpoint checks, 72 tests
of two moving gases with finite masses and 5,120 angular scatter
comparisons. The [independent replay](replay.txt) confirmed the cold
populations at mass ratios 1,836 and 72,945 and both 8,192-row stress
beams. The [package suite](sm158suite.txt) passed 6,314 checks,
[moving targets](sm158new.txt) passed 2,356, and [Case 49](sm158case.txt)
passed 64 criteria.

## Cost

The [warm comparison](final.txt) used 8,192 rows and a supplied workspace.
Both calculations allocated zero bytes. Ordinary and smaller-kick
cases ranged from 0.98 to 1.36 times the old time. The constructed
ambiguous Float32 beam changed 303 outputs and took 15.96 ms versus
1.72 ms. The Float64 beam changed 320 and took 16.13 ms versus 1.59 ms.
A 256-row Float64 correction cost 0.320 ms and zero bytes with scaling.
These stress results measure the cost of recovering the correct decision.

## Reproduction

Copy the scripts into a writable directory. Also save
`git show 8bc9c070:src/particles/collisions.jl` there as initial.jl.
Use the [parent settings](../README.md#reproduction). Run both.jl on
the earlier checkout with AFTER unset. Keep the histories and use
AFTER=true for scaled.jl on the revised checkout. Then run replay.jl
and finalrun.jl in fresh processes. The replay log omits standalone
formatter output. The package count in final.txt predates the separate
48 quarter-turn checks. The sm158 files include those checks.
