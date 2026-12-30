# CUDA implicit electromagnetic arithmetic and data transfers

## Finite large transverse velocities

For a neutral tracer, a zero-weight particle or two canceling
populations, a finite transverse velocity can survive the entire
step unchanged. Even the initial iterate used to overflow at
`(v + v)/2` for Float64 magnitudes above half the maximum value.
This produced six category 8 errors on [CUDA.jl 6.4.1](r841prior641.txt)
and [6.6.0](r841prior6.txt). The repeated tests include one and
three substeps, with exact restart and continuation.

If adding finite inputs overflows, their halves are exact. Add
those halves for the drift. Use that same mean for kinetic work
when its unhalved sum would overflow. Equal velocities or zero
weight give zero kinetic change. The [independent calculation](large_oracle.py)
checks [2,006 overflowing sums](r857large_oracle.txt) and a
nonzero change of 0x1.0000000000001p973. The production work
kernel must reproduce that change in its signed integer digits.

Using the revised [particle kernel](../../../ext/cuda_implicit_em/particles.jl),
the two registered files passed 3,150 assertions each on
[6.4.1](r841after641.txt) and [6.6.0](r841after6.txt). The tests
ran outside MPI on one RTX PRO 4000 Blackwell, driver 596.36,
with Julia 1.13.5, one compute thread and one BLAS thread.
Use a project with the package developed at the desired revision
and the corresponding CUDA release.

```
python -B benchmark/measurements/cuda_implicit_precision_2026_12_30/large_oracle.py
julia --startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes test/runtests.jl device/cuda_implicit_em_large.jl device/cuda_implicit_em.jl
```

## Closing work transfers

The closing work buffer contains 90 signed digits in each of five
channels. During the Maxwell derivative kernel a 45-bit mask marks
pairs of digits containing any nonzero word. These bits share the
otherwise idle error index on success. A failing work kernel keeps
its error index. Rechecking fields preserves the first mask. The host
reads the contiguous span covering every occupied pair, or none for
a zero mask. The same signed digit weights recover each exact sum.

The [resource driver](resources.jl) checks all five results against
an independently downloaded full buffer outside profiling and timing.
Each run checks the analytic mode or tracer motion and requires no
GPU allocation in 15 warm step samples. It compares the complete
physical snapshot at step 20 and the next step after separate
raw and archive restores, excluding runtime metadata. The following
CUPTI byte counts include both directions and exclude device copies.
Both releases gave the same amounts and kernel counts.

| Case | Before B | After B | Work B after | Kernels |
| --- | ---: | ---: | ---: | ---: |
| 9³ oscillator Float32, one substep | 3896 | 456 | 160 | 93 |
| 9³ oscillator Float32, four | 4544 | 1104 | 160 | 306 |
| 9³ oscillator Float64, one | 4040 | 600 | 160 | 121 |
| 9³ oscillator Float64, four | 4904 | 1544 | 240 | 376 |
| 17³ stationary charges, two, both types | 3968 | 368 | 0 | 102 |
| 17³ vacuum wave Float32, two | 3968 | 528 | 160 | 92 |
| 17³ vacuum wave Float64, two | 3968 | 768 | 400 | 92 |

Traffic fell by 68.5% to 90.7%. Timing varied in both directions.
For example the Float64 single-substep median rose from 2.84 to
3.32 ms on CUDA.jl 6.4.1. The same release's four-substep median
fell from 9.84 to 9.25 ms. These runs shared the workstation.

| CUDA.jl | Full buffer | Occupied span | Publication, large velocity and pair files |
| --- | ---: | ---: | ---: |
| 6.4.1 | [220](r842save641.txt) | [260](r842check641.txt) | [2,083](r842publication641.txt) |
| 6.6.0 | [220](r842save6.txt) | [260](r842check6.txt) | [2,083](r842publication6.txt) |

Use the same GPU project and flags above with `-O2` for the driver.
Run `resources.jl save <directory> all short` on the full-buffer
source including the large-velocity fix, then
`resources.jl check <directory> all short` on the revised source.
Use a separate new directory for each release. Run
`python -B mask_oracle.py` to [verify](r857mask_oracle.txt)
5,250 sparse and seven empty arrays independently.
