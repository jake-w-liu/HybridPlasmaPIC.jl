# Resolution of exact Yee orbit positions

These serial checks use Julia 1.13.5 on Windows with one thread.
The original is `7b3efdc9`. The candidate changes the [subcycle
coordinate checks](../../../src/integrators/implicit_yee_em_orbits.jl).
The checkpoint format and particle advance are unchanged.

## A missed contact

The [terminal reflection](turn.jl) starts a neutral marker at x = 1
with velocity −1 in a four-cell cavity. After two intervals of 1/8,
the next interval of 3/4 ends at the left plate. The recorded
velocity must be +1 and the left contact count must be one.

Let u be the smallest positive value of the storage type. Adding
u²/2 or u² to both the last exact opening and closing positions leaves
their public floating-point values unchanged. Both offsets passed
[the original reader](grid0turn.txt). After continuing, the public
position was zero, the velocity was −1 and no contact was credited.
This occurred for both two and four legs, Float32 and Float64.
The [repaired reader](grid1turn.txt) refuses all eight records.
Both readers also reject a non-dyadic offset.

## Why these offsets are impossible

Set b = −log₂(u), equal to 149 or 1074. Each classical leg adds
h/(2N) times the sum of two stored velocities. The step admission
requires h/(2N) to be normal and N to be a power of two. Both factors
are multiples of u, so no displacement can be finer than u². The
initial coordinate, period and plate positions are multiples of u.
Wrapping and reflection preserve the lattice. Thus u²/2 is impossible
even when the early history is unavailable.

When h is known, let r be the binary exponent of its reduced
denominator. The half-leg denominator needs at most
min(b, r + 1 + log₂(Nmax)) bits after the point. The first two
steps still have all intervals available because the time before the
second step equals the first interval. Here r = 3 for each interval,
so u² is also impossible. For longer histories the reader applies
the universal bound to the opening and closing coordinates.

For proper velocity, let e be the largest finite binary exponent in
the storage type and f the exponent of c. Each Lorentz factor is
bounded by 2^(e+2−f), including its upper dyadic enclosure. The
reciprocal of their sum uses at most 2p + e + 3 − f fractional
bits for precision p. The gradient uses h/N, saving one bit.
The check admits the extra 2p + e + 2 − f bits. This necessary
condition cannot establish the entire unrecorded trajectory.

## Replay and costs

The [serial periodic and PEC tests](grid1suite.txt) passed
1,729/1,729 including a damaged live opening, rollback, terminal
contact and nonuniform cells. A [fresh-process test](replay.jl)
used four unequal intervals including the represented 0.1. The
[old writer](gridwr.txt) passed 16 checks and the [new reader](gridrd.txt)
passed 48 checks for periodic and specular motion, both storage
precisions and both kinematic policies. All raw and archived histories
continued through 7/8 with the same exact position, velocity, clock
and count. The Float64 relativistic case needed 161 fractional bits.

[Two charged populations](cost.jl) used two and four legs in eight
cells. The old and new solvers had identical continuation digests
through both file formats. Below are five warmed medians from the
[original](grid0cost.txt) and [candidate](grid1cost.txt) runs.
Concurrent work limits the precision of comparisons.

| Operation | Time (ms) | Allocated bytes |
| --- | ---: | ---: |
| Setup | 1.620 → 1.511 | 452062 → 452094 |
| Two steps | 13.560 → 11.953 | 11215784 → 11215872 |
| Diagnostics | 1.219 → 1.086 | 482216 → 483480 |
| Raw save | 27.648 → 20.960 | 6342001 → 6342321 |
| Archive | 90.068 → 71.609 | 6383905 → 6384337 |
| Raw load | 7.643 → 7.865 | 5806613 → 5806821 |
| Archive load | 7.890 → 7.192 | 5824204 → 5824364 |

Peak process memory including compilation was 796 and 770 MiB.

## Reproduction

From this directory, set JULIA_PROJECT to an environment with the
selected checkout. Run the first two lines against the original,
the next two against the candidate and the last against both.
Use the same new directory for both replay commands.

```text
julia --startup-file=no -t1 -O0 turn.jl original
julia --startup-file=no -t1 -O0 replay.jl write DIR
julia --startup-file=no -t1 -O0 turn.jl repaired
julia --startup-file=no -t1 -O0 replay.jl read DIR
julia --startup-file=no -t1 cost.jl
```

From the candidate root use
`julia --startup-file=no -t1 -O0 test/runtests.jl models/implicit_yee_em`.
