# Classical D1/3V Yee PIC in single precision

On the RTX PRO 4000 Blackwell, Julia 1.13.5 with scalar indexing
disabled, the dedicated Float32 file passed 1,981 assertions on
[CUDA.jl 6.4.1](verify641.txt) and [6.6.0](verify66.txt). The first
6.4.1 allocation report accessed a nonexistent `bytes` property.
The corrected [benchmark](../../../cuda_yee_float32.jl) uses
`cpu_bytes` and `gpu_bytes`. After integration, each version passed
4,304 explicit checks, 1,787 implicit neighbors and 33 resource checks.

| CUDA.jl | Explicit Yee | Implicit Yee and ES | Transfers |
| --- | --- | --- | --- |
| 6.4.1 | [4,304](r455yee641.txt) | [1,787](r455implicit641.txt) | [33](r455transfer641.txt) |
| 6.6.0 | [4,304](r455yee6.txt) | [1,787](r455implicit6.txt) | [33](r455transfer6.txt) |

The [tests](../../../../test/device/cuda_yee_float32.jl) sum periodic
images independently and integrate the charge shape piecewise along
the orbit. They cover two-cell and eight-cell rings, CIC, TSC and PCS,
both signs of seam crossing, both admission policies and both transverse
currents. Of 513 device rotations, 385 met the four-ulp operation-scale
bound against exact rational arithmetic. The other 128 were rejected.
The two transverse vacuum polarizations match the discrete dispersion
relation within eight Float32 epsilons. Halving the uniform plasma
oscillator interval twice reduced field error by factors between 3.8
and 4.2. All 24 new schemas exercised raw and archive replay at steps
zero, one and two, with an additional step from each changed-count load.

## Resident storage and transfer counts

TSC with two subcycles and longitudinal correction has 57 Float32
grid rows, six Float64 rows and three ComplexF64 rows. Each marker
occupies 32 public bytes, 16 trial bytes, 12 previous velocity bytes,
eight opening-position bytes, 32 drift bytes and 16 alternate bytes.
Batch admission adds 40. Three Int64 status words complete the count.
For N cells and P particles the owned leaves therefore total
324N + 156P + 24 or 324N + 116P + 24 bytes. This excludes plans,
pool reservations, temporary reductions and host metadata.

For 4,096 cells at four particles per cell, per-particle admission
reduced resident leaves from 3,883,032 to 3,227,672 bytes. The nine-step
median dropped from 7.44 to 5.41 ms on 6.4.1 and from 7.25 to 4.74 ms
on 6.6.0. At 257 and 4,096 cells the measured step downloads fell
from 1,152 to 896 bytes. Each transfer was 24 bytes or smaller.
Initialization downloaded 976 bytes including the 720-byte mean.
No uploads appeared in the instrumented array calls. These counts
cover the two array copy methods in the benchmark. The active device
and stream were restored and the set of leaf addresses was unchanged.
The trials shared the GPU with other processes. Timing depends on
the selected policy and these inputs.

## Reproduction

Use an isolated project for each CUDA version resolving this checkout.
The initial private tree used `536097f4` plus the Float32 changes.
The integrated tests also included the signed TSC and centered current
changes. From the checkout outside MPI, set BLAS to one thread and run
Julia with `--startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes`.
Run `test/runtests.jl device/cuda_yee_float32.jl device/cuda_yee_em.jl device/cuda_yee_origin.jl`,
then `test/runtests.jl device/cuda_implicit_yee_em.jl device/cuda_implicit_electrostatic_origin.jl`
and the benchmark in separate processes. [reduce.py](reduce.py)
checks [the totals and memory counts](results.txt) from the logs.
This revision precedes the separate owner identity fix.
