# Reachable ion partners and cold neutral streams

Unequal-weight recombination selects from a vector of ion partners
with a 64-bit integer. For candidate ion i the weight is the larger
of the electron and ion weights. When the two choices have weights
1 and 2⁶⁵, zero selects the light partner. Reversing their order puts
that partner past the largest draw. A selection swaps the last
available ion into its place. A second selection must use this new
order. After the batch, an ion with weight left keeps its place in
the population.

Cold neutral streams have a different partition. Each interval is
proportional to its hazard evaluated at the incident velocity. The
scalar Xoshiro draw has 24 or 53 bits. Interchanging two streams
of equal relative speed with fractions in the ratio ε/8 to 1 gives
the same problem. A positive cross section alone cannot establish
that the saved target was selectable.

[Six raw and six archive loads](admissions.txt) accepted the
impossible edits on the earlier donor reader. [The new tests](check.jl)
compare the first draw in each interval against an independent count
of grid points. [All 15,000 comparisons](r450check.txt) and 76 file,
publication and recovery checks passed. The reader reconstructs bins
only where positions are determined. An earlier untouched ion can
have an unknown cell. This check cannot reconstruct its trajectory.

## Tests and costs

The first version passed the [reader tests](r440checks.txt) and 6,219
checks on [Julia 1.13.5](r440suite.txt) and [1.13.6](r447tests.txt).
[Case 49](r446full.txt) passed 64 of 64, with the original population,
rates and error limits. The [schema study](r446schema.txt) passed
330 checks. After a missing output folder interrupted the exhaustion
driver, the [repeat](r450exhaust.txt) in an existing folder passed 56.

On [two](r445r2.txt), [four](r445r4.txt) and [eight](r445r8.txt)
local Microsoft MPI ranks, the [migration trials](../../../transport/README.md)
passed 147 original and 3,988 additional assertions on every rank,
57,890 in total. These runs migrate particles after serial reaction
and restart. They do not advance a distributed reaction.

[The first compiler run](r440jet.txt) had no package report and
87 total. It flagged a second index through generic summation on
a one-stream tuple. One loop now computes both the selected interval
and the total hazard for survivor decisions. [The combined JET check](r453jet.txt)
passed with 86 total and no package reports. [The focused suite](r450suite.txt)
passed 6,219 again. Further review found additional constraints on
the cooling of multiple primaries.

[The original plan](plan.md) records the reduced sizes before the paired
runs. [Control](r440before.txt) and [candidate](r440after.txt) kept
the same file lengths in all six cases. The measurement driver copies
the expected state before advancing the source. The first draft
constructed this comparison after the advance and failed. Both readers
now check the saved state and continue the earlier files in a new
process. All 12 continuations agreed, including the [shared-loop repeat](r450after.txt).
In the [paired comparison](results.txt) the 256-cell wide case allocated
4.82% more during validation. The simultaneous 2,048-birth step took
1.413 ms to validate versus 1.248 ms. The two increases exceed the
investigation thresholds. The first rebuilds the ion bins and the
second checks each selected stream. Times of the unpaired repeat
were higher on this shared host.

## Reproduction

Use Julia 1.13.5, one Julia, FFTW and BLAS thread with
`--startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes`.
Use a test project pointing to each checkout. Start in the package root.
The reference is `2f34b620`. Run [bench.jl](bench.jl) by absolute path
with `prior OUTPUT` on the reference and `after OUTPUT` on the new
source, with the same absolute directory. [reduce.py](reduce.py)
uses seven warm samples and excludes compilation. The earlier candidate
used a separate sum for the survivor probability. On the final source
use `final OUTPUT` for that repeat. Also run check.jl and
`test/runtests.jl integrators/ionizing_e integrators/collisional_electrostatic particles/ionization_bounds.jl models/paired_empic.jl`.
Use the [original full Case 49 driver](../../../full49.jl) with an
isolated output folder. For the rank suite use the linked migration
procedure with tags r445r2, r445r4 and r445r8.
