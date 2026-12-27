# Work and momentum reduction on one NVIDIA device

Each marker contributes four Float64 values. All positive and negative
terms follow the existing adjacent-pair tree. A missing right child
leaves the left child unchanged. The new kernel loads at most 256 rows
into 8 KiB of shared memory and reduces up to eight levels. Every block
publishes one root in its first row. A later launch joins those roots.
The first nonfinite pair still rejects the operation.

The helper serves the single-device electrostatic velocity bath,
self and cross Coulomb channels, and the rank-local MPI bath.
The latter still needs execution on distinct devices.

## Paired measurements

[The driver](compare.jl) contains the one-kernel-per-level reduction
from `ee576580`. It times both methods within the same Julia 1.13.5
process on Windows with an RTX PRO 4000 Blackwell, driver 596.36.
Each pair uses identical samples seeded with 913. Input restoration
and synchronization precede timing. Timing includes the status and
receipt downloads and final synchronization. Four blocks of 31 pairs
alternate the first method. Other workstation processes were active.

Entries are the median of the four block medians in microseconds.
The last column counts blocks in which the new method had the smaller
median across both versions. Raw samples and CUPTI counts are in the
[6.4.1](tr1cost.txt) and [6.6.0](tr2cost.txt) logs.

| Rows | Launches old → new | CUDA.jl 6.4.1 old → new | CUDA.jl 6.6.0 old → new | Lower median |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 2 → 1 | 59.75 → 56.75 | 68.55 → 61.80 | 7/8 |
| 257 | 9 → 2 | 97.30 → 66.00 | 166.85 → 106.05 | 8/8 |
| 4,096 | 12 → 2 | 336.40 → 169.95 | 131.85 → 64.65 | 8/8 |
| 65,537 | 17 → 3 | 183.50 → 58.75 | 234.75 → 108.65 | 8/8 |
| 1,048,576 | 20 → 3 | 333.60 → 156.45 | 315.25 → 156.15 | 8/8 |

The profiled reductions each returned 24 status bytes and 32 result
bytes. All timed calls used zero new device bytes and matched the
previous receipt bit for bit. Both runs passed 2,540 checks each.
The timings measure this reduction alone. Dispersion was substantial,
especially in the 4,096-row run.

## Correctness and restart

[Independent CPU tree checks](../../../test/device/cuda_transfer_tree.jl)
cover signed zero, odd lengths, wide exponents, cancellation and
overflow in local or later merge levels. On [6.4.1](tr1reg.txt)
the focused physical run passed all 66 checks. On [6.6.0](tr2reg.txt)
the same checks and the electrostatic source and bath groups passed
1,210 checks. A [fresh 6.6.0 process](tr2reader.txt) passed all 88
continuation checks on the [6.4.1 files from the previous reduction](../cuda_cartesian_bath_2026_12_27/README.md#cross-version-replay).

Run outside MPI with one thread and the selected CUDA project.

```sh
julia --startup-file=no -t1 --project=ENV --check-bounds=yes test/runtests.jl device/cuda_transfer_tree device/cuda_electrostatic.jl device/cuda_electrostatic_cartesian_bath
julia --startup-file=no -t1 --project=ENV benchmark/measurements/cuda_transfer_tree_2026_12_27/compare.jl
```
