# Coupled ray replay and cost

The [plan](plan.md) compares `31ef65af` with the four changes
`6020b2a1`, `8c179027`, `f95975d2` and `aacbb617`. These runs
precede the subsequent review of partial ion doses and small optical
depths. Julia 1.13.5 ran each history in a fresh process.

The broader [regression selection](phys86run.txt) passed 7,663
assertions. [JET](phys86jet.txt) reported no package errors and
86 external findings. The [independent coupled test](rf86coupled.txt)
passed 847 assertions. Orders were 1.8432 for mesh, 2.0001 for
particle loading, 0.9298 for dose in time and 0.9975 for velocity
in time. The [original experiment](../raycon_m063_2026_12_27/README.md)
defines these separate limits.

## Live feedback

Each of six electron writers passed 39 assertions and each of six
ion writers passed 49. Separate readers passed 26 assertions each
for [electrons](rf86eread.txt) and [ions](rf86iread.txt), including
the last 32 steps from raw and archived states at step 96. Both the
ratio of medians and the median paired ratio passed the factor 1.5
screen for all timings and allocations. An advance block is 32 steps.
Peak memory includes compilation.

| Receiver | Advance before, s | Advance after, s | Allocation before, GB | Allocation after, GB | Raw and archive at step 128, bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Electron | 4.419 | 4.737 | 2.76817 | 2.76822 | 46139 and 46695 |
| Ion | 4.447 | 4.250 | 2.73808 | 2.73812 | 59164 and 59720 |

[All ratios](history_cost.txt) can be reproduced with
`python history_cost.py`. The script checks the number and order
of timed observations after warmup. The files rf86ea1.txt through
rf86eb3.txt give electron histories. Replace e by i for ion
histories. Tree a is the parent and b is the candidate. Run
[raycon_history.jl](../../raycon_history.jl) with write or ion-write
and a fresh path for each trial in the order a1, b1, b2, a2, a3,
b3. For the candidate reader use read or ion-read with b3 first
and the remaining five paths in their original order. The linked
[study](../raycon_m063_2026_12_27/README.md) documents the environment
and the separate [coupled test](../../raycon_coupled.jl).

## Prescribed schedules

The independent [scheduled experiment](../raycon_schedule_2026_12_27/measure.jl)
started at `1aab6da7` and used 240 markers with three and 257 knots.
The [original](scheduledBase.txt) and [candidate](scheduledPatch.txt)
writers passed 132 checks each. A [fresh reader](scheduledReplay.txt)
passed 48 new and 48 historical continuation checks. The separate
exploratory focused ray in that log recovered no prior receipt.

The [first comparison](summaryCosts.txt) passed all 28 allocation
screens and 26 of 28 time screens. For three knots with resolved
deposition, elapsed ratios of medians and paired ratios were 1.974
and 1.139 for steps, 1.526 and 1.608 for archive saves. Both flags
remain. A reverse-order pair recording GC times for the
[original](gcBase.txt) and [candidate](gcPatch.txt) passed 28 of
28 elapsed and allocation screens. [Repeat](summaryGC.txt) ratios
of medians were 1.007 and 1.118 for these operations. All timings
share the workstation. No speedup or exclusive timing claim follows.
