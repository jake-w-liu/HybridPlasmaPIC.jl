# Exact receiver observations

A diagnostic rebuilds the current endpoint and checks it against
the stored receipt before reporting any field. For the detached
observation, sum the stored Cartesian field squares and densities
on each toroidal ring before multiplying by its common volume.
Accumulate the magnetic flux products with the radial weights
before applying the angular spacings. The wall traces use the
exact sections and turns already built for the endpoint.

For each marker in a circular section the axial moment uses
`R₀ + r cos θ` before rounding the major radius. Accumulate the
expanded binary products with reusable integers. Shaped grids
keep their represented major radius and exact unit direction.
Ions with material contact use the Cartesian position recorded
in their wall phase. The linear momentum uses the common exact
species reduction.

## Diagnostic alone

On Julia 1.13.5 use [snapshot.jl](snapshot.jl) with the same
[affinity and thread settings](../affinity/plan.md) as the history
study. Run `write D` with `9a964c1d`, then `read D` in a separate
process with the current changes on `b47ecc9e`. The directory D
must be new. Use the same driver in both processes. At each size,
advance four steps, save or compare the complete result and then
measure five diagnostic calls, collecting garbage before each.
[The control](r392a.txt) passed 36 checks and
[the candidate](r392b.txt) passed 40, including equality of every
field with the control.

| Radial cells | Receiver | Median before (ms) | Median after (ms) | Allocation reduction |
| ---: | --- | ---: | ---: | ---: |
| 8 | electron | 151.1 | 110.3 | 41.68% |
| 8 | ion | 230.7 | 89.7 | 69.80% |
| 16 | electron | 787.5 | 524.4 | 42.44% |
| 16 | ion | 1,305.9 | 436.4 | 70.20% |

Regenerate the [table](snapshot.txt) with `python -B snapshot.py`.
These shared-machine timings exclude the checkpoint and continuation.
The [full comparison plan](plan.md) retains the 1.5 thresholds and
the two writer targets, including GC.

The [annulus tests](r392annulus.txt) passed 5,506 assertions on
`test/runtests.jl models/toroidal_annulus meshes/toroidal_annulus raycon/annulus`.
The new exact references cover both precisions, circular and
shaped sections, zero weights and products that exceed or fall
below floating-point range. [JET](r392bjet.txt) reported no
package errors.

## Full receiver and continuation costs

The 24 Julia processes in the [plan](plan.md) completed with 1,747
test assertions. The A sources were `c12fad74`. The B source tree
was byte-identical after line ending normalization to `c56fec97`.
These runs predate the live ramp and linked ray fixes. The comparison
includes all intervening receiver changes. The table above isolates
the diagnostic alone.

All 68 pooled larger-grid screens and all 34 pooled long-history
screens passed. The individual second larger-grid pair still
flagged electron archive reading at eight cells (2.125933 by medians,
2.210489 by paired ratios) and 16 cells (1.608848, 0.916800).
The prior eight-cell diagnostic flag is retained in the earlier
study. None of the long-history pairs was flagged.

| Cells | Receiver | Median raw write, B/A | Median archive write, B/A | Raw bytes allocated, B/A | Archive bytes allocated, B/A |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8 | electron | 0.676649 | 0.546673 | 0.629624 | 0.632931 |
| 16 | electron | 0.594762 | 0.425421 | 0.600946 | 0.604807 |
| 8 | ion | 0.225676 | 0.369205 | 0.412339 | 0.418362 |
| 16 | ion | 0.356697 | 0.385000 | 0.454677 | 0.463269 |

All eight writer medians fell and each allocation fell by more
than 36%. Over 128 intervals, the median cost of advancing 32
intervals went from 4.190 to 1.241 seconds for electrons and
4.312 to 1.020 seconds for ions. Final file lengths matched.
The [two paired](r393read1.txt) [reader runs](r393read2.txt) and
[older writer comparison](r393cross.txt) passed 120 assertions
each. [Mixed launches](r393mixed.txt) passed 154 checks. The
[electron](r393eread.txt) and [ion](r393iread.txt) readers each
passed 30 checks across seven histories.

Load [affinity.jl](../affinity/affinity.jl) before each of the
[larger-grid](../../scale.jl), [subset](../../transport/subset.jl)
and [supplied-ray](../../transport/attempt.jl) drivers and
[long histories](../../../../raycon_history.jl). The initial tags
`r393a1`, `r393b1`, `r393b2` and `r393a2` identify the four larger
writers. For the longer histories an e or i precedes the revision
letter and there is an additional A3 B3 pair. Regenerate the
[larger-grid](cost.txt) and [long-history](long_cost.txt) tables with
`python -B cost.py` and `python -B long_cost.py`. Shared-host costs
include GC and give no exclusive scheduling guarantee.

## Later live-source run

The [post-ramp study](linked/README.md) passed all 102 pooled screens, with two individual time flags and larger peak process memory.
