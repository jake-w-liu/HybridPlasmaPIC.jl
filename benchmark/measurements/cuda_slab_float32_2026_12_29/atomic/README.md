# Preserving small differences in Float32 slab deposition

On one RTX PRO 4000 Blackwell the original compare-and-swap loop was
particularly expensive when many particles deposited into the same
cells. The [first measurements](../README.md#memory-and-timing) also
show large timing variation. Here both kernels run on the same inputs
and allocations, in alternating order, with a separate device timer.

## When native addition is safe

Let u be the smallest positive normal Float32, 2⁻¹²⁶. Each nonzero
contribution t has already passed the normal-range check. When
|t| ≥ 2⁻¹⁰¹ the distance to the closest other finite Float32 is at
least 2⁻¹²⁵ = 2u. At the boundary the smaller interval lies on the
side toward zero. Two consequences apply for any prior finite sum.

1. If that sum is subnormal, its magnitude is strictly below u.
   With or without flushing that input to zero, nearest rounding
   gives t.
2. For a normal prior sum of the opposite sign, the exact result
   is zero or has magnitude at least 2u. The same sign cannot
   produce a subnormal. Flushing the output cannot change the sum.

Overflow still fails the existing finite-value check. For smaller
contributions, compare-and-swap retains the Float32 rounding
including subnormals. Every thread selects the instruction for its
own addend. No decision reads a possibly obsolete estimate of the
current sum. Both instructions update the same aligned word atomically.

The [device control](limits.jl) compares both implementations with
384-bit sums rounded once to binary32. On [6.4.1](r616limits641.txt)
and [6.6.0](r616limits6.txt), all 40,636 guarded sums agreed. Forcing
native atomic addition everywhere changed 1,896 sums on each release.
Adding the negative largest subnormal to 2⁻¹⁰², for example, should
give the preceding Float32. Native addition returned 2⁻¹⁰².

The [registered tests](../../../../test/device/cuda_slab_kernels.jl)
cover every normal exponent, mixed signs and 4,096 concurrent additions
to one word with exact partial sums. The new tests also passed with
the [original implementation](r614original.txt) on Julia 1.13.5 and
CUDA.jl 6.6.0. The [6.4.1](r614slabs641.txt) and [6.6.0](r614slabs6.txt)
integration runs on Julia 1.13.6 each passed 5,691 checks and 736
reference and partition controls.

## Paired measurements

The [driver](paired.jl) reads the original charge kernels from
`930d6356`. All shared helpers are unchanged. Each process runs
31 alternating pairs per configuration after three warm-ups per
kernel. The first round ran [6.6.0](r615paired6.txt) then
[6.4.1](r615paired641.txt). The second ran [6.4.1](r616paired641.txt)
then [6.6.0](r616paired6.txt). The [summary](summary.txt) retains
all 62 pairs per row, including interruptions on this shared system.

Each CUDA event interval includes a halo clear and a 256-thread
launch, repeated five times or twice for the cluster. Times are per
call. A second wall timer measures one call including the status
reset and synchronized status read. After each interval the driver
verifies status and checks every halo entry against a direct shape
sum. The times exclude downloading and checking the halo.

All four cases use 512 cells. Short and long use 16,384 and 131,072
markers, respectively, cycled over the cells with four offsets and
four weights. The cluster uses 131,072 markers sorted into 64
occupied cells. The small-charge case repeats the long pattern with
the charge multiplied by 2⁻⁹⁶, forcing the guarded path. All workloads
have exactly representable partial sums in both precisions.

For the long Float32 case the following times are medians in µs.
The ratios are the medians of the within-pair device time ratios.
The revised kernel won all 62 event comparisons in every row.

| CUDA.jl | Shape | Old device | New device | New / old | Old wall | New wall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 6.4.1 | CIC | 921.57 | 40.10 | 0.044 | 1,108.70 | 119.90 |
| 6.4.1 | TSC | 2,585.40 | 59.80 | 0.023 | 4,516.30 | 2,104.85 |
| 6.6.0 | CIC | 841.33 | 38.40 | 0.046 | 1,742.50 | 251.55 |
| 6.6.0 | TSC | 1,922.36 | 64.29 | 0.033 | 2,205.50 | 144.70 |

For the Float64 control, median paired device ratios were 0.999–1.000.
The small-charge control gave 0.956–1.004. Host allocation medians
were unchanged or smaller. Wall times include scheduling delays.
Only local charge deposition was timed. Step-level costs, MPI
transport and scaling across physical devices remain open.

## Reproduction

From the checkout root use a Julia 1.13.6 project with this checkout,
MPI.jl 0.20.29 and each pinned CUDA.jl version. Keep one OpenBLAS
thread and run outside MPI on a real NVIDIA GPU. If running in a
source archive, set `HPIC_REPOSITORY` to the local Git repository
containing the original commit.

```sh
d=benchmark/measurements/cuda_slab_float32_2026_12_29
julia --startup-file=no --threads=1,0 --heap-size-hint=1550M --project="$CUDA_PROJECT" "$d/slabs.jl"
julia --startup-file=no --threads=1,0 --heap-size-hint=1550M --project="$CUDA_PROJECT" "$d/atomic/limits.jl"
julia --startup-file=no --threads=1,0 --heap-size-hint=1550M --project="$CUDA_PROJECT" "$d/atomic/paired.jl"
python -B "$d/atomic/verify.py"
```

The [reduction](verify.py) reads the archived logs and recomputes
the checks, medians and pair counts in `summary.txt`.
