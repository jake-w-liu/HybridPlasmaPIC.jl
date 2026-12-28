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

## Exact work across CUDA releases

[The comparison](legacy.jl) reads both versions' original files and
compares every field after separating out the five work channels and
runtime provenance. On steps 77 and 78, only work differed. Three
channels of the larger wave differed by 4.34 × 10⁻¹⁹ at step 77.
In the large oscillator the grid work discrepancy reached 4.44 × 10⁻¹⁶
at step 78. Run `legacy.jl DIR641 DIR6` on 6.4.1 with the corrected
solver. [All 48 checks](work102hist641.txt) passed. The old
snapshots loaded under their original runtime, continued to the old
next state and saved again without changing the untagged policy.

New solves now report the exact sum of represented rows and mark
the rule in the interval report. No floating reductions are needed
for the five channels. Each tagged record must reproduce that exact
rule. The [device tests](../../../test/device/cuda_implicit_work.jl)
include a direct rational sum, a false tag and a change by the least
positive Float64 in one rational total.

Repeat the same four problems in fresh processes, including both file
formats. A reader compares its own 77-step trajectory and the next
step against the writer, then repeats the comparison through each
restore. Only runtime provenance is excluded.

| CUDA.jl | Arguments to measure.jl | Checks |
| --- | --- | ---: |
| 6.6.0 | `write NEW6` | [56](work102w6.txt) |
| 6.4.1 | `read NEW6` | [64](work102r641.txt) |
| 6.4.1 | `write NEW641` | [56](work102w641.txt) |
| 6.6.0 | `read NEW641` | [64](work102r6.txt) |

The table compares the original writers above with the two fresh
writers on the same device. CUPTI gave the same byte and call counts
on both releases. Host allocation and median step time use the same
64 measurements per process.

| Case | New download bytes / calls | CUDA.jl 6.4.1 host bytes | CUDA.jl 6.6.0 host bytes | 6.4.1 ms | 6.6.0 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rest | 608 / 16 | 107,743 → 96,000 | 63,023 → 50,128 | 2.671 → 1.774 | 2.259 → 2.319 |
| Wave, 256 cells | 1,216 / 25 | 250,427 → 228,968 | 109,563 → 86,536 | 4.897 → 3.909 | 4.077 → 4.033 |
| Wave, 4,096 cells | 1,256 / 25 | 304,983 → 273,916 | 123,303 → 97,284 | 5.399 → 5.600 | 5.000 → 4.638 |
| Oscillator | 840–880 / 19 | 286,255 → 262,024 | 96,335 → 74,528 | 7.646 → 7.190 | 7.053 → 6.837 |

The two large cases downloaded 74% and at least 80% fewer bytes.
The rest state on 6.6.0 and the 4,096-cell wave on 6.4.1 took longer
in the writer comparison. Allocation reductions were consistent across
these runs. The samples do not establish peak process memory bounds.

Adding `device/cuda_implicit_work` to the earlier integrated selections
gave [6,163 passes on 6.4.1](work102all641.txt).
The same selections passed [6,163 checks on 6.6.0](work102all6.txt).
The 6.6.0 run with `legacy.jl DIR6 DIR641` also passed the [48 historical
checks](work102hist6.txt) under its own runtime.
