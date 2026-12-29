# Live RF costs after the exposure and ancestry changes

The [repeat plan](plan.md) compares A `c12fad74` with B `b9ddb6db`.
It covers the first-half live pressure correction and the additional
linked-ray checks. It predates the subsequent bound on supplied dose.
All 24 processes exited normally with 1,747 assertions in total.
See the [earlier study](../README.md) for the original controls.

| Cells | Receiver | Raw write time B/A | Archive time B/A | Raw allocation B/A | Archive allocation B/A |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8 | electron | 0.557908 | 0.434840 | 0.629626 | 0.632931 |
| 16 | electron | 0.540838 | 0.437784 | 0.600942 | 0.604804 |
| 8 | ion | 0.197158 | 0.825349 | 0.412340 | 0.418364 |
| 16 | ion | 0.351463 | 0.496449 | 0.454573 | 0.463268 |

All eight pooled writer medians fell. Allocations fell 36.7–58.8%.
In the 128-interval histories, the median time to advance 32 intervals
fell from 4.151 to 1.248 seconds for electrons and 4.086 to 0.938 seconds
for ions. Peak process RSS rose 20.7% and 22.7% respectively. Final
file lengths matched. The [receiver](cost.txt) and [history](long_cost.txt)
tables pass all 68 and 34 pooled screens. Two individual comparisons
exceeded 1.5, including GC.

* The first pair's eight-cell electron raw read took 210 → 333 ms,
  ratios 1.581 by medians and 1.649 by paired samples.
* The third long electron pair's raw save took 28.8 → 51.8 ms,
  ratio 1.799. Its pooled time ratio was 0.859.

Keep those flags alongside the prior archive read observations.
These shared-host results cannot establish an exclusive latency bound.

## Reproduction

Repeat the [processor affinity protocol](../../affinity/plan.md) using
the B drivers. Use fresh output directories with the same tags as in
the prior study, replacing `r393` with `r408`. Run the larger writers
A1 B1 B2 A2, then the [two](r408read1.txt) [readers](r408read2.txt),
[prior files](r408cross.txt), [original](r408orig.txt),
[mixed](r408mixed.txt) and [supplied](r408supplied.txt) launches. For
each long history append A3 B3 to that writer order, then run the
[electron](r408eread.txt) or [ion](r408iread.txt) reader. Run
[python -B cost.py](cost.py) and [python -B long_cost.py](long_cost.py)
to regenerate the tables.
