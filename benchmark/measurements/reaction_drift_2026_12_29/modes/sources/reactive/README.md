# A cold reservoir after local reactions

## Can the earlier reaction explain the saved opening?

The [four-cell row](births.jl) starts at [1, 1, 1, 1] with
one positive whole-cell shift per step and no feed. Each
reaction consumes 1/4. The saved state after step three has
[3/4, 3/4, 1, 1] just before the last shift. Replacing that
row by [3/4, 7/4, 0, 1] and changing the corresponding
closing cells preserves the total, final shift and last
reaction. A withdrawal cannot explain the 7/4. A separate
test moves 1/2 from a nonuniform cold bath to a disconnected
empty row and preserves the total momentum and energy.

Both readers at `71fcbbbb` admitted all three altered histories.
Each lost a birth on the next step. The next unused ID fell
from 11 to 9 in both concentration cases and from 7 to 5
in the cross-row case. The revised readers refused all six
files without changing the destination or its next draw.
Unedited files produced the same continuation as a live run.

| Test | Julia 1.13.5 | Julia 1.13.6 |
| --- | --- | --- |
| Earlier reader, 30 checks | [Reproduced](r658before.txt) | [Reproduced](r654before.txt) |
| Revised reader, 30 checks | [Passed](r658after.txt) | [Passed](r654after.txt) |
| Three-dimensional oracle, 1,186 checks | [Passed](r658oracle.txt) | [Passed](r654oracle.txt) |
| Stock, Maxwellian target and removal, 1,704 checks | [Passed](r658suite.txt) | [Passed](r654suite.txt) |
| Alternating sums, 2,732 checks | [Passed](r658modes.txt) | [Passed](r654modes.txt) |

The 1.13.5 rerun also retained the [40 regional refusals](r658regional.txt)
and [64 alternating mass refusals](r658jump.txt).

## Bounds

Within each connected region, denote earlier additions by A and
earlier consumption and drain by D. Every later periodic remap
is a convex average of translations. It preserves positivity
and mass. Thus the changes from all propagated additions are
nonnegative with sum A and the propagated losses have sum D.
If R bounds the total transfer rounding, the two signs of the
perturbation have mass at most A + R and D + R, respectively.

For stock, R is the product of the number of earlier steps,
2⁻¹²⁷, the number of moving axes and the sum of the initial
weight and feed in the region. A constant unforced stock row
has zero rounding. The partial integral of a linear feed can
give a nonbinary denominator. Only for the integer comparisons,
round a copy down and add its discarded weight to D. The separate
balance still uses the original exact values. A cold moment bath
with one velocity retains it on withdrawal. Its common carrier can
move rounding remainders across regions, so R uses the global
initial mass and one projection per step. Each region must
balance after restoring its own earlier debits to within R.

Consequently an initial range [l, h] becomes at most
[l − D − R, h + A + R]. An alternating mass sum can exceed
its initial magnitude by at most A + D + 2R.
Each cell enters two adjacent differences along an axis, so
the corresponding extra total variation is at most twice
that amount. The drift and squared norm tests use the larger
sign bound max(A, D) + R. These are necessary conditions.
The archive does not record each earlier translation.

## Independent calculation and cost

The [3D oracle](oracle.jl) sums the rational overlaps of each
donor with its periodic neighbors, then integrates a partial
ramp, decides the reaction from its own optical depth and
Xoshiro stream and applies the drain. The velocity is positive
in x, negative in z and zero in y. The planes have different
feed, drain and reaction histories. Each of the six runs had
two births in eight variable steps. The checkpoint and archive
from step four reproduced all later diagnostics and draws.
The maximum absolute cell discrepancy was 1.258 × 10⁻³⁸ or
less with the profiled supply, zero in the unsupplied controls.

The [paired cost driver](../../../paired_cost.jl) measures
the common unforced path, with six grid and model combinations,
eleven alternating pairs per comparison and controls for
unchanged and doubled work. All 18 screens passed on
[1.13.5](r658cost.txt) and [1.13.6](r654cost.txt). Both median
ratios for the changed code were between 0.834 and 1.079.
Minimum allocated bytes increased by 0.47–1.06%.
The measurements exclude I/O and active source processing.

## Reproduction

Use one BLAS thread. Set `STUDY` to the directory of this file,
`OLD` to the earlier checkout and `PROJECT` to a project pointing
to the current working directory. First run the birth test with
`baseline` from the earlier checkout using its project. Switch
to the revised checkout and its project for these commands.

```sh
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project="$PROJECT" -O1 --check-bounds=yes "$STUDY/births.jl" fixed
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project="$PROJECT" -O1 --check-bounds=yes "$STUDY/oracle.jl"
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project="$PROJECT" -O1 --check-bounds=yes "$STUDY/../../../paired_cost.jl" "$OLD"
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project="$PROJECT" -O1 --check-bounds=yes test/runtests.jl integrators/ionizing_es_cell_stock integrators/ionizing_es_maxwellian_target integrators/ionizing_es_removal_moments
python -B "$STUDY/verify.py"
```
