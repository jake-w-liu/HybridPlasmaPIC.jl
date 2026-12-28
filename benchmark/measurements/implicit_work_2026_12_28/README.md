# Signed implicit work on the NVIDIA workstation

## Transferring occupied bins

An accepted periodic Yee step computes five signed sums over particle
and grid rows in 90 bins each. At `f497ad38` the host downloaded
3,600 bytes even when every digit was zero. The trial locates the
outermost occupied bins in the endpoint constraint kernel. A digit
can contribute to a carry even when the final sum is zero, so the
transfer keeps the entire interval. The exponent of the first bin
sets the scale. A [device probe](../../../test/device/cuda_implicit_work.jl)
tested every slot, both signs, carries, the entire range and the
empty interval on 2, 13 and 257 cells. All [1,917 checks](work101span.txt)
passed on CUDA.jl 6.4.1.

Run [measure.jl](measure.jl) from the root of the indicated checkout.
Use separate CUDA.jl projects with one Julia and BLAS thread, Julia
1.13.5 and an RTX PRO 4000 Blackwell outside MPI. The table uses three
CUPTI captures after ten warm steps, then medians over 64 steps.
Each row also tests raw and archive continuation after step 77.
Times include the step's synchronization. The workstation was shared.

| CUDA.jl 6.6.0 | Original bytes / calls from device | Trial bytes / calls | Host bytes before → after | Time in ms before → after |
| --- | ---: | ---: | ---: | ---: |
| Rest, 8 cells | 4,304 / 23 | 608 / 16 | 63,023 → 50,128 | 2.259 → 1.758 |
| Wave, 256 cells | 4,752 / 31 | 1,256 / 30 | 109,563 → 100,904 | 4.077 → 5.165 |
| Wave, 4,096 cells | 4,752 / 31 | 1,296 / 30 | 123,303 → 113,732 | 5.000 → 5.235 |
| Oscillator, 65,536 particles | 4,416 / 25 | 880–920 / 24 | 96,335 → 89,004 | 7.053 → 7.346 |

The [original](work101orig.txt) used `measure.jl write DIR6`.
[The first repeat](work101new.txt) used the transfer change alone.
[The integrated repeat](work101cost6.txt) included the overflow
correction in `cd448120`. Both used `measure.jl read DIR6`. No host
uploads appeared. The reduction in bytes was reproducible. The
measurements do not establish a uniform speedup.

## Cross-version discrepancy

The integrated selections passed 4,235 checks each on [6.4.1](work101all641.txt)
and [6.6.0](work101all6.txt) using `test/runtests.jl device/cuda_implicit_yee_em device/cuda_implicit_fixed_charge device/cuda_implicit_origin device/cuda_pec_midpoint device/cuda_pec_origin`.
On 6.4.1 [the original](work101orig641.txt) also passed 56 checks
writing its own files with `measure.jl write DIR641`. Reading the
original 6.6.0 data under 6.4.1 [failed](work101cost641.txt) with
52 passes, eight failures and four errors. The wave with 4,096 cells
and the oscillator differed at the step-77 boundary and again at 78.
Restore rejected the work report for both file formats. The historical
policy still relied on the CUDA.jl floating reduction for well-resolved
sums. Matching histories on the smaller grids did not reveal the
difference.
