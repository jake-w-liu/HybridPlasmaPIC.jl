# Resident coupling and diagnostic controls

The physical runs use Julia 1.13.5 with one application thread, one BLAS
thread, CUDA.jl 6.4.1 or 6.6.0 and the RTX PRO 4000 Blackwell on Windows.
Run the retained drivers from the matching package root in a test
environment pointing to that checkout with CUDA and MPI installed.
The drivers check the selected device and that MPI stays uninitialized.

## CAM-CL guide field

A constant axial field of 2⁵² has exactly zero derivative. On five prime
lines the original D1 [diagnostic observations](guide-original.txt)
at `5fc74037` ranged from 4.00010 to 6.41182 before and after a step.
Both extrema of the field remained exactly 2⁵². The host FFT saw the
uniform offset. The corrected D1 diagnostic uses the same line reduction
as the Cartesian diagnostic. The energy still uses the original field.

[cam.jl](cam.jl) runs the registered interval tests and the
[prime-line replay](camreview.jl) at lengths 53, 103, 127, 257 and 317.
The reference magnetic energy is N × 2¹⁰³. Both implementations returned
exactly zero divergence, preserved the step number and reloaded identical
snapshots. The [6.4.1](r555cam641.txt) and [6.6.0](r555cam6.txt)
runs each passed 208 assertions on `c4ccdbaa` with the CAM-CL, axial
coordinate and weighted gather corrections applied.

```sh
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project="$CUDA_ENV" -O1 --check-bounds=yes --heap-size-hint=1G benchmark/measurements/cuda_explicit_cic_2026_12_29/weighted/cam.jl
```

## Open axial Hall coordinates

At a spacing of 2¹⁰⁰ the position 2⁻¹⁰⁰⁰ is positive but its Float64
cell fraction rounds to zero. A particle of weight 2⁹⁷⁰ contributes
2⁻²³⁰ to the second node after division by the cell width. A second
particle contributes the same amount. The [original solve](axial-original.txt)
published half the required density and reloaded it without complaint.

The [device test](../../../../test/device/cuda_models.jl) requires refusal
before initialization and at both checkpoint readers, with no change
to accepted state. The exact endpoint and a first normal fraction remain
valid. The coupled selection passed 5,402 assertions each on
[6.4.1](r555registered641.txt) and [6.6.0](r555registered6.txt) on the
same combined source as the guide-field tests. An earlier invocation
with the nonexistent selection `coupling/gather` stopped during test
selection. Only these corrected runs count.

```sh
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project="$CUDA_ENV" -O1 --check-bounds=yes --heap-size-hint=1G test/runtests.jl coupling/deposit coupling/shapes device/cuda_coupling device/cuda_electrostatic_replay device/cuda_models device/cuda_primitives
```
