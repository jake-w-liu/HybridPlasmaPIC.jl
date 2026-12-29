# Receiver runs on logical processor 4

Following the [declared order and thresholds](plan.md), all 24
processes completed on Julia 1.13.5. Run the [same drivers](../both/README.md)
with `-L` and the absolute path to [affinity.jl](affinity.jl).
Only the workers' masks changed. Other jobs on the Core Ultra 7
265K kept access to the same processor. These data apply to
`c12fad74` and `0572a5b8` before subsequent repairs.

The [larger-grid tables](cost.txt) show 63/68 passes in the first
pair, 67/68 in the second and 66/68 pooled. All eight raw and
archive writer medians improved by 9.8–42.8% and allocation fell
23.9–39.9%. The eight-cell ion archive median fell from 488.3 to
279.4 ms. Two pooled electron timings at sixteen cells missed a
1.5 screen. Construction gave 1.563 for the ratio of medians.
Archive reading gave 1.593 for the median of paired ratios.
The [unrestricted record](../both/cost.txt) remains separate.

The four writers passed 134 checks each. The [first](r355read1.txt),
[second](r355read2.txt) and [historical](r355cross.txt) readers
passed 120 each. [Subset writing](r355orig.txt) and [cross-version
reading](r355mixed.txt) passed 109 and 154 checks, and the
[supplied history controls](r355supplied.txt) preserved the
expected rejections.

The [128-step comparisons](long_cost.txt) passed 34/34 pooled
screens and all individual screens. Electron and ion advances took
0.937 and 0.905 times their respective control medians. Each of
six electron writers passed 39 checks and each of six ion writers
passed 49. The [electron](r355eread.txt) and [ion](r355iread.txt)
readers passed 30 each. Regenerate both tables with `python -B
cost.py` and `python -B long_cost.py`.
