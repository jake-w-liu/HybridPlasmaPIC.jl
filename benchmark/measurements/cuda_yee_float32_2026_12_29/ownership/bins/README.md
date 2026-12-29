# Exact PEC layer energy and current deposition receipts

The old host reduction allocated a new shifted integer and a sum for
each of 176 digits in every bin array. The revised reduction accumulates
the occupied powers in place with one reusable scratch integer. It still
checks every digit against the original headroom. Aggregate digits can
exceed both the radix and the size of a Windows C long.

The [independent tests](../../../../../test/device/cuda_yee_energy_bins.jl)
compare a positional reference against synthetic empty, dense and sparse
receipts, including the maximum signed 64-bit value and invalid bins.
A physical driven run compares all four field stages, both sign buckets
and the stored impulse work with exact sums from the device fields.
The registered combination with cuda_yee_em.jl passed 1,393 checks each
on [6.4.1](r482bins641.txt) and [6.6.0](r482bins6.txt).

## Alternating the reductions

[The paired driver](paired.jl) advances a driven layer and reads its
electric and magnetic energy and signed current receipts. It alternates the
two reductions in 13 warm pairs of batches of 32, checking exact
agreement after every batch. All 58 assertions passed per version.
The table reports median microseconds per complete set of ten sums.

| CUDA.jl | Cells | Earlier µs | Revised µs | Earlier host bytes | Revised host bytes |
|---|---:|---:|---:|---:|---:|
| [6.4.1](r485paired641.txt) | 64 | 498.48 | 11.76 | 444,344 | 3,528 |
| 6.4.1 | 1,024 | 536.33 | 10.19 | 444,344 | 3,528 |
| [6.6.0](r485paired6.txt) | 64 | 347.45 | 7.06 | 444,344 | 3,528 |
| 6.6.0 | 1,024 | 295.02 | 7.10 | 444,344 | 3,528 |

## Full operations

[Recomputed medians](results.txt) use the [earlier driver](../cost.jl)
unchanged. Each run passed 288 checks of steps and file operations.
At 1,024 cells a layer step fell from 2.17 to 1.39 ms on
[6.6.0](r482cost6.txt) and 2.21 to 1.64 ms on [6.4.1](r482cost641.txt).
Host allocations fell from 477,096 to 36,280 and from 489,672 to 48,840
bytes respectively. Layer steps used zero additional device allocation.
All measured layer operations allocated less host memory. Some file
writes took longer in separate processes on this shared machine, up to
1.573 times the earlier 64-cell archive save on 6.6.0. The paired
reduction results above isolate arithmetic from I/O.

Use [the same environment](../README.md) at `53536e68` for the earlier
costs, then add the revised bin decoder. Run the two Julia drivers by
absolute path outside MPI. Use the filters `device/cuda_yee_energy_bins.jl
device/cuda_yee_em.jl` and run [reduce.py](reduce.py) with Python 3.
The two models without a layer are retained as timing controls.
