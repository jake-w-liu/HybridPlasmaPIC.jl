# Coupled power, live history and larger receivers

The [plan](plan.md) keeps the original 1.5 resource screen, including
collection time. All 34 comparisons passed for the 128-step histories.
Two of 68 comparisons flagged elapsed costs on the larger grids.
Reversing the order and including the conversion correction flagged
two different costs. Neither large-grid pair passed every screen.

## Launch and response

[Independent SI calculations](r302coupled.txt) passed 847 checks.
At the reference temperatures the electron fractions were
0.6661846027240819 and 0.6661846026527691. The mesh and deterministic
loading orders were 1.843 and 2.000. Halving the interval gave ion
dose and velocity orders of 0.930 and 0.997. The [electron
calculation](r302feedback.txt) passed 174 checks with orders of 0.9998
for pressure and 0.9996 for absorbed energy. The [broader group](r305run.txt)
passed 10,454 assertions. After the [conversion repair](conversion/README.md),
the [independent calculation](r312coupled.txt) and [2,198 package
assertions](r312test.txt) passed again.

## Histories

Run [raycon_history.jl](../../raycon_history.jl) with `write DIR`
for electrons or `ion-write DIR` for ions, in the order in the plan.
For each receiver pass the final directory and the five others to
`read` or `ion-read` in a new process. The six files for each pair
of revisions agree at steps 32, 64, 96 and 128. Both raw and archive
files continued from step 96 to step 128. See the [electron](r302eread.txt)
and [ion](r302iread.txt) readers.

| Receiver | Heat released | Pending | Outside | Unallocated |
| --- | ---: | ---: | ---: | ---: |
| [Electron](r302eb3.txt) | 5.0997204364 | 0 | 0.3650693848 | 2.5352101787 |
| [Ion](r302ib3.txt) | 0.0328235257 | 0.0156621546 | 2.5910676655 | 5.3604466542 |

The launch is eight units in each row. The driver checks exact
accounting before printing rounded shares. [history_cost.py](history_cost.py)
recreates the [34 paired comparisons](history.txt) for `aacbb617` and
`f3350347` from the six independent writers per receiver.

## Increasing the mesh and population

Use [scale.jl](scale.jl) with `write DIR` on each revision and
`read DIR BASELINE` in a new reader. The two radial sizes and
receiver types span 1,632 to 12,672 markers. The original
[reader](r308read.txt) and both subsequent readers
([new files](r316read.txt), [earlier files](r316prior.txt)) passed
120 checks each. Four intervals and two continuation steps test
both formats. No allocation or file-size comparison exceeded 1.5.

| Pair | Elapsed screen | Ratio of medians | Median paired ratio |
| --- | --- | ---: | ---: |
| [First](scale.txt) | Electron diagnostic, 8 | 2.102 | 1.187 |
| First | Ion raw save, 16 | 1.580 | 1.580 |
| [Reversed](reverse.txt) | Electron archive, 8 | 1.510 | 1.139 |
| Reversed | Electron archive read, 16 | 1.801 | 1.844 |

Run [scale_cost.py](scale_cost.py) for the first table. For the
second, call its `report` with `samples("r316a.txt")` and
`samples("r312scale.txt")`. Timings share the workstation with
other jobs. These are serial CPU results.
