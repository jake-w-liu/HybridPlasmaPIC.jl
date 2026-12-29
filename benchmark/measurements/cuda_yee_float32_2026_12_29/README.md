# CUDA Yee object identity, cross-version restart and memory

The old owner comparison used the same mutable species list as both
the supplied and expected list. A [new wrapper](owners_probe.jl)
over the same arrays passed that test. The original caller retained a
coordinate array that had become scratch. On the following step the
solver [overwrote that array](pre641.txt) in both precisions. A tuple
now holds independent references to the original objects. Resize and
changed-count restore still work on those objects.

[Both](post641.txt) [private runs](post66.txt) passed 193 checks including
26 identity tests and 132 mixed-population assertions on 255, 256 and
257 markers. The formatted version at `7b241fb2` plus the owner change
and contemporaneous implicit changes passed all the following checks.

| CUDA.jl | Explicit with ownership | Implicit Yee and ES | Array copy tests |
|---|---|---|---|
| 6.4.1 | [4,462](r465explicit641.txt) | [1,787](r465implicit641.txt) | [33](r465transfer641.txt) |
| 6.6.0 | [4,462](r465explicit6.txt) | [1,787](r465implicit6.txt) | [33](r465transfer6.txt) |

## Cross-version restart

A single particle crosses the periodic seam during the continuation.
The [6.4.1 writer](r467writer641.txt) saved raw and archive files at
steps zero, one and two for all 24 supported classical Float32 schemas.
The [6.6.0 reader and writer](r470cross6.txt) and [6.4.1 reader](r470reader641.txt)
each loaded 144 files into empty owners, checked each complete state
and matched the next uninterrupted step exactly. The writer and
reader versions are checked separately. The initial benchmark required
the **live** version strings to equal those of the other runtime.
[All 288 initial failures](comparison-error.txt) printed identical
data apart from the CUDA and cuFFT package versions. The corrected
benchmark predicts those two fields from the reader and retains exact
equality for all other fields, including the GPU.

## Driver traces and cost

[CUDA.jl 6.4.1](r469resources641.txt) and [6.6.0](r469resources6.txt)
each passed 304 resource and replay checks. At four particles per cell
with two subcycles, TSC and longitudinal correction, the driver trace
showed one eight-byte upload per step in both precisions. This transfer
was invisible to the [initial array API counters](initial/README.md).
The largest individual host download was 24 bytes on both meshes.

| Policy at 4,096 cells | Float64 owned bytes | Float32 owned bytes | Float64 downloaded | Float32 downloaded |
|---|---:|---:|---:|---:|
| Batch | 5,734,424 | 3,883,032 | 1,240 | 1,152 |
| Per particle | 4,685,848 | 3,227,672 | 920 | 896 |

[Eleven alternating pairs](results.txt) show that the smaller resident
state does not guarantee faster stepping. On the larger mesh, median
Float32 steps took 1.029–1.049 times the corresponding Float64 times.
The Float32 batch scheme checks both ends of every orbit. Earlier
Float64 batch records lack opening positions. On the larger mesh,
Float32 batch save and restore allocated about 46.6 MB on the host
versus 17.9 MB. The largest restore ratio was 4.72. A [follow-up study](bounds/README.md)
reduced host allocation in raw Float32 batch restore to 3.28 MB at this
size. Both studies ran on a shared machine.

## Reproduction

Follow the [initial project setup](initial/README.md). Use the explicit
filters `device/cuda_yee_float32 device/cuda_yee_owner.jl device/cuda_yee_em.jl device/cuda_yee_origin.jl`
in test/runtests.jl. Use [restart.jl](restart.jl) with `write A` under
6.4.1, `read A write B` under 6.6.0, then `read B` under 6.4.1 with
two separate, initially empty directories. Run [resources.jl](resources.jl)
in a fresh process per project from the source root. [reduce.py](reduce.py)
checks CUPTI totals and reconstructs the timing and allocation medians.
