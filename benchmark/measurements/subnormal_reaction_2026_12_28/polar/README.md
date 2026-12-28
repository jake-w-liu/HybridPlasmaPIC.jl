# Almost axial collisions and the first nonzero depth

On the [old source](polar133prior.txt), rounding the squared cosine
before subtracting it from one changed a near-pole transverse kick.
One subnormal case stored a minimum quantum where the independent
direction required zero. The following ionization then admitted a
spurious birth. The ordinary-speed controls also crossed a threshold.
The corrected path retains the multiplication remainder, reduces
the azimuth in turns and forms a small axial increment directly
when the incoming relative velocity lies along the axis.

A separate decision occurs at half of the smallest subnormal.
Rounding the norm or multiplying rate and speed first can put the
depth on the wrong side of this boundary. Use the squared components
and full product for the ambiguous decision. A uniform draw above
twice the smallest normal cannot change a hit in this interval. The
sampler still consumes the same draw. Tiny velocities use a common
binary rescaling and a certified square root with an exact fallback.

## Evidence

The [new source](polar133proof.txt) passed ten polar checks, 120
history checks, 16 independent physics checks, two midpoint checks
and 72 cell-pair moment and sampling checks. The histories combine
four depth cases, elastic and ionizing channels, both precisions and
both checkpoint formats. A newly possible cold birth or elastic
exchange has its own policy. Old positive decisions remain readable.
The [fresh reader](polar133angles.txt) passed another 96 history
checks and the three package suites passed 3,911 assertions. The
[complete workstation Case 49](polar134case.txt) passed all 64.
Its CSV was identical to [the earlier rows](../rc110case.tsv)
on changing tabs to commas.

There is a deliberate change in rare seeded velocities. The
[bitwise comparison](polar134full.txt) failed eight complete-vector
equalities across ordinary batches. This result is retained.
[Independent direction checks](polar135all.txt) replayed the same
draws against 256-bit directions. Five velocities changed per
precision among 14 × 16,384 ordinary samples. All were near a
pole. The axial component was unchanged and the Euclidean error
decreased in every changed vector. The maximum absolute component
error can stay equal when the axial error dominates. The generator
states agreed. This check also retained the 23,906 random nonzero
probability comparisons with exact arithmetic. The independent
program passed 24,082 assertions and [the formatted rerun](polar135formatted.txt)
passed the same checks.

## Alternating costs

Each row uses 13 alternating calls per source on 16,384 particles,
after warmup. These are local wall-time and allocated-byte medians
from polar135all.txt. The baseline functions come from the original
collisions.jl and run in the same Julia process.

| Velocity and rate | Storage | Median ms before → after | Median bytes before → after |
| --- | --- | ---: | ---: |
| Ordinary | Float32 | 0.828 → 0.833 | 448 → 448 |
| Ordinary | Float64 | 0.910 → 0.877 | 448 → 448 |
| Tiny, saturated | Float32 | 107.875 → 5.925 | 57,931,400 → 128,648 |
| Tiny, partial | Float32 | 111.178 → 5.462 | 61,657,128 → 53,288 |
| Tiny, saturated | Float64 | 118.034 → 5.650 | 78,774,720 → 448 |
| Tiny, partial | Float64 | 129.823 → 7.168 | 92,144,064 → 448 |

The 18.1–20.9× improvement applies to the two tiny-speed regimes.
Ordinary timings varied in both directions. These are serial CPU
measurements and cannot establish a speedup for a complete simulation.

## Reproduction

Use Julia 1.13.5, one Julia and BLAS thread, startup disabled,
-O1 and bounds checks. The reference checkout is 78665f11 and
the corrected checkout used the six changed files over 60e6b186.
Use the corresponding project from each checkout root. Copy these
scripts into a separate shared scratch directory. Put a copy of
the reference src/particles/collisions.jl under base/src/particles
in that directory and create a case49 directory beside base.
Start a fresh process for each command, giving the path to the
script in the shared directory.

1. Use the reference checkout for `prior.jl old`.
2. Use the corrected checkout for `proof.jl new strict`, then
   `azimuth.jl read strict` and `case49.jl`.
3. Run `pairedfull.jl` to reproduce the historical equality misses
   and `all_angles.jl` for the independent directions and timing.
