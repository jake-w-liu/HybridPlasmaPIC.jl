# Return the five work sums once per outer step

Every accepted internal solve checks work contributions on the device.
Only the last interval supplies the work report for diagnostics and
restart. Previously every internal solve returned the signed bins and
reconstructed five rationals on the host. Delaying that reconstruction
until the last interval removes one 3,600-byte download for each
intermediate solve. The kernels that calculate the contributions,
their error checks and the per-trial status reads still run.

## Physical measurements

Both CUDA.jl releases on the RTX PRO 4000 Blackwell gave the same CUPTI
counts for 9³ and 17³ uniform oscillators with four markers per cell.
The baseline includes the [independent divergence check](../divergence/README.md).
Transfer totals include the eight-byte upload and all 72-byte status
reads. Device-local copies are excluded.

| Storage | Substeps | Kernels before and after | Status reads | Earlier bytes | Revised bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Float32 | 1 | 93 | 4 | 3,896 | 3,896 |
| Float32 | 2 | 164 | 7 | 7,712 | 4,112 |
| Float32 | 4 | 306 | 13 | 15,344 | 4,544 |
| Float64 | 1 | 121 | 6 | 4,040 | 4,040 |
| Float64 | 2 | 206 | 10 | 7,928 | 4,328 |
| Float64 | 4 | 376 | 18 | 15,704 | 4,904 |

For four substeps the median host allocation fell by 40,133 to
43,637 bytes per call across the eight comparisons. Every one of the
720 warm samples reported zero device allocation. These are fifteen
samples per case, collected after four warmups and a profile.
[Sample medians](summary.txt) include both improvements and slowdowns.
For example, the Float32 17³ four-substep median on 6.4.1 rose from
9.69 to 11.61 ms. Other GPU workloads were active and these timings
do not establish a throughput improvement.

The earlier code wrote raw checkpoints and archives before and after
advancement for both clocks, both precisions and D1–3. The new reader
on the opposite CUDA.jl version compared all fields, particles, reports
and history after restore, zero interval and the next step. Only the
runtime metadata changes. The two writers each passed 180 checks and
the two readers each passed 504. All four processes passed 102
transfer, allocation and phase checks apiece.

## Reproduction

Follow the [project pins and flags](../README.md#reproduction) with
Julia 1.13.5 outside MPI. Use the earlier P18 sources and
`resources.jl` at `e43ef334` for writers. Use this change for readers.
Run [compare.jl](compare.jl) by absolute path from the active tree.
It loads the resource assertions belonging to that tree. Use absolute,
initially absent directories for the writers and the same directories
for the opposite readers. The [reducer](verify.py) verifies the counts
and recomputes the medians with `python -B verify.py`.

| CUDA.jl | Earlier | Revised |
| --- | --- | --- |
| 6.4.1 | [write DIR641](r549before641.txt) | [read DIR6](r549after641.txt) |
| 6.6.0 | [write DIR6](r549before6.txt) | [read DIR641](r549after6.txt) |
