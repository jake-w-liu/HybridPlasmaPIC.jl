# Cold transport on even periodic grids

## A changed birth decision

In eight cells, translate `[1,1,1,2,1,1,4,3]` twice by half a cell.
The opening stock for the third step is
`[11,6,4,5,6,5,7,12]/4`. Interchanging cells three and four
preserves the mass histogram, total variation, squared jumps,
loss of contrast, squared distance from the shifted initial stock
and largest pointwise discrepancy. A final whole-cell translation
of the edited stock gives a consistent last interval.

The [independent calculation](oracle.py) finds a change from
zero to 1/2 in the magnitude of the alternating sum. For stored
moments, the neutral mass multiplies both quantities by five.
A whole-cell shift preserves or reverses each alternating sum.
Fractional shifts are convex combinations of those shifts.
Rounding can change the sum by at most twice the mass moved
by rounding. The [exact controls](oracle.txt) cover 1,666 signed
sums in 588 histories. Rounding was active in 527 histories.

The [continuation experiment](births.jl) uses one electron,
one ion and one random stream. The first three draws give no
births. The fourth draw at seed 17 is about 0.362606. The two
possible stocks, 1 and 5/4, give probabilities 0.312711 and
0.374216. On the [old implementation](a254-baseline-births.txt),
32 continuations gained an extra pair and 32 missed a pair.
The 64 cases cross Float32 and Float64, both directions, two
target cells, stock and moment transport, constant and tabulated
cross sections, and raw and archive readers.

The [first change](a254-fixed-births.txt) and the
[revised implementation](r642fixed.txt) refused all 64 edits
before changing the destination. The unedited states, next
events, random streams, fields and counters matched uninterrupted
runs. Julia 1.13.6 reproduced the [416 original checks](r636baseline.txt)
and the [480 revised checks](r636fixed.txt) with the same 32 extra and
32 missing births before correction, followed by 64 refusals.
This condition applies to earlier unforced cold transport.
It does not reconstruct the entire sequence of intervals.

## Arithmetic and cost

Group cells by the parity of each even axis in a connected region.
The sums of each pair of bins become their sum and difference.
After at most three passes over at most eight bins, the first
bin holds total mass and the remaining bins hold all independent
alternating sums. The loop reuses the integer conversion buffer.
The [direct signed sums](modes.jl) include sliced arrays, joint
sign patterns and both sides of the rounding limit.

| Julia 1.13.5 checks | Result |
| --- | --- |
| [Opening, event and reader checks](r642fixed.txt) | 480 passed |
| [Alternating sums and bounds](r642modes.txt) | 2,732 passed |
| [Transport and interval controls](r642motion.txt) | 26,496 passed |
| [Registered cell and target tests](r642suite.txt) | 2,354 passed |

The [original timing](a254-baseline-cost.txt) and the
[first implementation](a254-fixed-cost.txt) include the comparison
with `023ce48c`. The second local tree used `a7732c4a`, whose
reservoir source is byte-identical to `6ac2efb9`. Relative to `6ac2efb9`, the first implementation
added 0.33–1.18% in allocated bytes on six 1,024-cell problems.
[Reusing the integer buffers](r642cost.txt) reduced that additional
cost to 0.24–0.54%. Both the ratio of medians and the median
of paired ratios stayed between 0.925 and 1.116. All 18 timing
screens passed, including identical and double-work controls.
The results measure the validator alone. On Julia 1.13.6 the
[arithmetic](r636modes.txt) and [transport](r636motion.txt) totals
matched Julia 1.13.5. The [18 timing controls](r636cost.txt)
passed with changed ratios between 0.943 and 1.055.

## Reproduction

Use one Julia thread, one BLAS thread and a project bound to each
checkout. Set `STUDY` to the absolute directory containing this file.
Use an unmodified tree at `6ac2efb9` as `OLD`. Run the first command
from that tree with its project, then switch to the revised tree
and project. The command flags below match the in-place measurements.

```sh
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project="$OLD_PROJECT" -O1 --check-bounds=yes --heap-size-hint=1280M "$STUDY/births.jl" baseline
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project="$PROJECT" -O1 --check-bounds=yes --heap-size-hint=1280M "$STUDY/births.jl" fixed
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project="$PROJECT" -O1 --check-bounds=yes --heap-size-hint=1280M "$STUDY/modes.jl"
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project="$PROJECT" -O1 --check-bounds=yes --heap-size-hint=1280M "$STUDY/../paired_cost.jl" "$OLD"
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project="$PROJECT" -O1 --check-bounds=yes --heap-size-hint=1280M test/runtests.jl integrators/ionizing_es_cell_stock integrators/ionizing_es_maxwellian_target
python -B "$STUDY/oracle.py"
python -B "$STUDY/verify.py"
```
