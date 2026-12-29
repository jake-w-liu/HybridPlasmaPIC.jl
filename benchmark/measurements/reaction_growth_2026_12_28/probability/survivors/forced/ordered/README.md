# A single ordered assignment for all ionizing primaries

Consider three equal-weight primaries at A, B and A, in that order.
The two recorded births are at A and B. The first two primaries
can account for them in order. If the last primary would have hit
with certainty, it could also match the first birth in isolation.
It cannot do so while leaving a later primary at B. Checking both
sequences separately let this impossible history through.

The [earlier readers](r398baseline.txt) accepted 12 damaged raw and
archive histories and changed each destination. The [corrected
readers](r398finaljoint.txt) rejected all 12 without publication.
The positive controls include repeated sites where skipping the
first compatible primary is required. Both runs passed their 60
assertions. The baseline assertions require the erroneous behavior
to reproduce.

## Matching rule

Every birth must have a distinct matching primary in storage order.
Each primary with a certain hit must be matched. A surviving
electron known to have changed velocity since partial recombination
must also be matched. Each match checks position, weight and the
available evidence of its velocity transition.

The reader tries the earliest compatible assignment while reserving
one birth for each mandatory primary still to come. If a mandatory
row cannot advance that assignment, a second pass keeps all possible
matched prefix lengths as disjoint intervals. An optional primary
can only increase the upper end of a reachable interval by one.
A mandatory primary advances the compatible lengths by one and
discards all others. It can split an interval. The remaining rows
and mandatory matches bound the possible lengths at every step.

The first pass takes linear time. In the ambiguous case the second
pass can take time proportional to the product of the primary and
birth counts. It stores two lists of intervals, each bounded by the
number of births plus one. A temporary bit vector marks mandatory
primaries. No checkpoint fields were added. A compatible ordered
assignment remains a necessary condition when primary IDs and
incident velocities are missing.

## Reproduction

Use the [same environment and flags](../README.md) as the first
study. In separate processes run [joint.jl](joint.jl) on
`8ae588e7` without arguments, then on the updated source with
`check`. The updated tree was built from the same source as this
earlier validation candidate with only the three assignment and
regression files changed. Run [prefix.jl](prefix.jl) and
[retake.jl](../retake.jl) on the updated code.

[Enumeration](r398finalprefix.txt) of every compatibility matrix
with up to four primaries and three births, followed by 10,000
seeded cases with up to twelve primaries, passed 159,631 assertions.
The first integration attempt incorrectly returned a temporary mask
as part of the detached neutral product state. Three valid product
restores failed their type check. Returning the mask separately
preserves the existing replay type. The [new run](r398verify.txt)
passed 7,086 package checks, 120 earlier damaged-file assertions
and 68 late-exhaustion assertions.
