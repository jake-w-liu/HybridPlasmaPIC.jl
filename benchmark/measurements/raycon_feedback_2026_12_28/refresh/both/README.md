# Both live receivers after the split and archive changes

Use [the same settings and source definitions](../provenance/README.md)
with `c12fad74` as the baseline. The candidate also includes the
[split correction](../../transport/split/README.md). This comparison
predates the subsequent standalone checks. Invocation and sample
order follow the [short](../radical/README.md#larger-live-histories)
and [long](../accepted/README.md) studies. Recreate the tables with
`python -B cost.py` and `python -B long_cost.py`.

The [128-step comparison](long_cost.txt) passed all 34 cost screens.
Electron archive time fell from 77.9 to 27.1 ms. Ion archive time
fell from 175.7 to 127.7 ms. The advance ratios were 1.053 and 0.865.
Each electron writer passed 39 checks and each ion writer passed 49.
The [electron](r348eread.txt) and [ion](r348iread.txt) readers both
passed 30 checks, including old files and continuation.

All four larger-grid writers passed 134 checks each. The
[first](r348read1.txt), [second](r348read2.txt) and [historical](r348cross.txt)
readers passed 120 each. In the [cost tables](cost.txt), 67 of 68
rows passed in the first pair, 51 in the second and 62 in the pooled
comparison. All allocation and size screens passed. The eight writer
allocations fell by 23.9–39.9%. Only one of the eight median time
ratios was below one. The six pooled flags were electron setup,
diagnostics, raw write and raw read at eight cells, ion diagnostics
at eight cells and ion setup at sixteen. These observations fail
the overall time targets. They do not establish the cause. See the
[affinity study](../affinity/plan.md) for the separate repeat.
