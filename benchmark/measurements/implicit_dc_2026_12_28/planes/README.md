# Transverse projection in the presence of a large gradient

An x-dependent x component contributes only a mean and a gradient on
an odd periodic grid. Adding a zero-mean signal of this form must leave
the divergence-free part unchanged. With the [global mean
correction](../README.md) alone, two axis permutations lost an amplitude
of 2/3 in both precisions. The [pencil probe](pencil-before.txt) also
lost an independent transverse magnetic wave. [Forty of 42 prime-axis
controls](pure.txt) exceeded 256 machine epsilons. In the [old
histories](pl149old.txt) the single-sample work per unit time should be
one. It became zero in Float32 and approximately −21.33 in Float64.

The new calculation subtracts a nearly planar term before the forward
transform and retains the original mean. A per-mode magnetic projection
preserves the transverse component. In 1D and 2D the implicit solver
copies the current outside the spatial axes directly. Explicit Nyquist
handling is unchanged. If transform scaling would leave a subnormal
mean, the pencil solver can restore it after undoing the scale. Four
[small-mean checks](tiny-before.txt) previously failed at this boundary.

## Reproduction on Julia 1.13.5

Use the serial and MPI environments from the [mean tests](../README.md).
Copy these Julia scripts into one writable directory and run from each
package root with one BLAS and FFTW thread and
`--startup-file=no --threads=1,0 -O1 --heap-size-hint=1G --check-bounds=yes`.

1. Run hist.jl with HPIC_WRITE_PLANES set to 1 on the earlier projection
   code (the P18 changes at `0c1ac249` over `2fc827a7`). It passed
   96 writer checks for 32 histories spanning both precisions, both
   dimensions and schemas 1 through 8. Keep the raw and archive files.
2. Set HPIC_WRITE_PLANES to 0 and run
   `final.jl models/implicit_em models/spectral_projection models/full_pic`
   with the new projection over `0c1ac249`. The [reader](pl149new.txt)
   passed 480 checks preserving the old reports and correcting the next
   interval. It also passed 214 independent field and work checks, 42
   prime-axis checks and 7,210 package assertions. For an 11³ grid
   the metadata calculation allocated 3,784 and 4,120 bytes per field
   triplet in Float32 and Float64 respectively.
3. Run one-final.jl under two local MPI ranks. [Each rank](pl149controls2.txt)
   passed four scaled-mean, four explicit and 60 projection assertions
   in the named test sets. With each rank running mpi/pencil_implicit_empic,
   the rank-local totals were [1,303](mpi2.txt), [2,403](mpi4.txt) and
   [4,603](mpi8.txt). The [four-rank adjacent tests](adjacent/mpi4.txt)
   passed 1,865 checks in mpi/pencil_empic and mpi/pencil_fourier.

The extrema cost one additional maximum reduction of 6(nx + ny + nz)
values per distributed residual. These cases do not establish accuracy
for arbitrary mixed scales. A separate 5 × 5 × 3 trial with an unrelated
subnormal transverse wave still showed loss when the removed gradient
set the input scale.
