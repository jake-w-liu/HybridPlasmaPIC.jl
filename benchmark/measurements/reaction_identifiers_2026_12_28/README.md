# Common-weight reaction identifier costs

## Comparison plan

Compare the `93308e46` parent with the new implementation on the same
Intel Ultra 7 265K using Julia 1.13.5, one Julia and BLAS thread, -O2.
Use the [standard 65,536-marker run](../../ionizing_electrostatic.jl)
with the default seeds on `equal_pairs`. Keep `unequal_pairs` and
`gas` as controls. Measure setup, five steps, diagnostics, raw save and
restore, file length and process peak. Require identical histories and
diagnostics and an exact next step after loading each parent's raw
and archive files. The common-weight case must allocate less than
the [earlier 5,167,815 bytes](../reaction_growth_2026_12_28/pre_cost.txt)
per step before the added ID checks, with those checks retained.
Screen paired times at 1.5× and repeat flagged operations before
drawing performance conclusions. Test sparse UInt64 identifiers,
duplicates, vacancies, growth, compaction and rollback separately.

## Measurements

The candidate changes only identifier validation in the implementation
at `93308e46`. For dense populations, at most 32 bits are reserved per
entry of the longest relevant population. A sparse identifier space
continues to use a set. The high-water check precedes indexing in
both cases. The separate cold-gas reader change at `385fda39` was
outside this comparison.

Run `benchmark/ionizing_electrostatic.jl measure DIR equal_pairs unequal_pairs gas`
with a separate directory for each tree. Then run [repeat.jl](repeat.jl)
from each tree with the candidate and parent directories in that order.
The [parent](ids105before.txt) and [candidate](ids105after.txt) recorded
the same 540 removals, with 6,709,113-byte common-weight checkpoints.
The minimum allocation over five steps fell from 6,168,229 to 3,037,958
bytes, down 50.7%. The median time changed from 15.39 to 13.87 ms.
The observed peak resident set at that point was 988,012,544 and
959,692,800 bytes respectively. These process peaks include compilation.

In the initial unequal-weight control, save rose from 41.26 to
77.50 ms and restore from 30.96 to 46.78 ms. The following medians
are over 31 warm samples for [the parent](ids105repbefore.txt) and
[the candidate](ids105repafter.txt). They include wall time during GC.
Neither increase exceeded the screen on repeat.

| Operation | Parent ms | Candidate ms | Parent bytes | Candidate bytes |
| --- | ---: | ---: | ---: | ---: |
| Common-weight setup | 14.18 | 6.77 | 15,010,326 | 8,749,784 |
| Common-weight diagnostics | 4.89 | 2.05 | 3,192,454 | 62,215 |
| Common-weight save | 27.05 | 21.29 | 6,887,968 | 623,259 |
| Common-weight load | 13.40 | 12.47 | 17,885,269 | 14,757,062 |
| Unequal-weight save | 43.61 | 45.41 | 22,562,941 | 22,556,582 |
| Unequal-weight load | 42.08 | 43.01 | 40,385,534 | 40,385,566 |
| Gas save | 21.62 | 24.50 | 322,080 | 324,192 |
| Gas load | 16.00 | 18.15 | 28,775,437 | 28,775,469 |

The [three histories](ids105replay.txt), diagnostics, raw saves and
continuations matched. Each repeat reloaded both raw and archive
inputs and checked the next step. [Eighteen earlier models](ids105old.txt)
also resumed exactly. The [focused suite](ids105unit.txt) passed 461
checks and the [combined suite](ids105tests.txt) passed 17,673 with
bounds checking. [JET](ids105jet.txt) reported no package errors.
These measurements cover local validation. Changes in other processes'
memory use and scheduling can affect wall times.
