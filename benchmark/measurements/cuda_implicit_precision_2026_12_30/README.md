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
