# Four-call controls for every survivor workload

The original [four-call study](../screens4.txt) covered unequal pairs
and atoms in cells. The doubled mixed-atoms control had missed in the
[one-call study](../screens1.txt). The [additional plan](plan.md)
applies the same screen to all six cases. Every row includes GC.

| Revision | Mixed atoms, equal | Doubled | Changed | Screens passed |
| --- | ---: | ---: | ---: | ---: |
| [1b13163c](r423early.txt) | 1.259 / 1.207 | 2.311 / 2.019 | 1.136 / 1.145 | 18/18 |
| [Later reader](r428current.txt) | 1.036 / 1.056 | 2.104 / 2.095 | 0.961 / 0.948 | 18/18 |

The left value is the ratio of medians and the right is the median
of paired ratios. The [reduction](comparison.txt) retains both scores
for every case. Neither run cancels the original one-call failures.
The four-call block amortizes the different frequency of collections.

The [first later run](r423current.txt) stopped at a return-value
comparison. Since the forced-assignment change, replay returns a
pair of the original feedback and an additional constraint on birth
matching. The [updated driver](current.jl) checks that the entire
feedback agrees, requires the extra result to be empty on these files
and compares all leaves after a full restore before timing. All six
files passed. Timed calls still run the complete validators.

Use the [original inputs](../README.md) generated with `281dabe9`
and Julia 1.13.5. From each checkout run the driver by absolute path,
passing the `281dabe9` checkout, its input directory and 4. Use
`--startup-file=no --threads=1,0 -O1 --heap-size-hint=1G` and one
BLAS thread. The [original driver extended to six models](all.jl)
uses `1b13163c`. The later build uses `58ac6c6d` with the thermal
change from `24a0f024`. These timings predate the rare donor check.
[compare.py](compare.py) reproduces the table from all 396 pairs.
