# Geometry and exact ion grouping in the receiver workload

All 24 Windows processes in the [declared study](plan.md) completed.
The control used `c12fad74` and the candidate used `9440be98` plus the
geometry and grouping changes published in `2b68a399`. Both followed
the [affinity protocol](../affinity/plan.md) and the [same driver
arguments](../both/README.md). The machine ran other jobs throughout.

## Larger grids

All eight pooled writer medians improved. Time fell 34.36–68.11%
and allocation fell 36.70–58.77%. The sixteen-cell ion archive
went from 1,092.9 to 348.9 ms. Peak resident size increased
11.2–21.1%. Final raw and archive sizes did not change.

The [full results](cost.txt) show 67/68 passes for each pair and
67/68 pooled. The eight-cell electron diagnostic missed the time
screen in both pairs. Its median rose from 191.5 to 444.1 ms.
The ratio of medians was 2.320 and the median of paired ratios
was 1.954. Allocations fell only 1.48%. The [first](r370b1.txt)
and [second](r370b2.txt) candidate processes recorded nonzero GC
time for three of the six samples. All samples remain in the
reduction. The measurements do not isolate a cause.

The four writers passed 134 checks apiece. The [two](r370read1.txt)
[readers](r370read2.txt) and a [historical reader](r370cross.txt)
passed 120 each. The [subset writer](r370orig.txt) passed 109 and
the [new reader](r370mixed.txt) passed 154. The [supplied transport
checks](r370supplied.txt) include valid and truncated histories.

## Histories through 128 intervals

The [longer comparison](long_cost.txt) passed all 34 pooled
screens. Median advance time was 0.275 times the control for
electrons and 0.253 for ions. Each of six electron writers passed
39 checks and each of six ion writers passed 49. Both fresh
readers passed 30 each for [electrons](r370eread.txt) and
[ions](r370iread.txt). One of the 102 process pair comparisons
exceeded 1.5. The second ion construction rose from 21.675 to
46.775 ms, a factor of 2.158. Its pooled ratio was 1.118.

Run `python -B cost.py` and `python -B long_cost.py` to regenerate
the two tables. Both compare median ratios and ratios of medians
against the original 1.5 limit. The remaining miss keeps the
larger-grid cost gate open.
