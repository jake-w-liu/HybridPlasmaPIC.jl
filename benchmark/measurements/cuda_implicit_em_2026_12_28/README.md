# Cartesian implicit Maxwell block on NVIDIA

The [field test](../../../test/device/cuda_spectral_maxwell.jl)
advances a prescribed raw current and two charges on periodic grids
with 9, 9×7 and 9×7×5 nodes. It exercises the field solve in isolation.
An odd number of points on each axis leaves only one zero derivative
mode. The time step is 1/8 and c = 2. On the nonzero Fourier mode
k = (1,…,1) the polarization is e = (−k₂,1,0), with omitted components
of k set to zero. The opening electric field is e cos(k·x).
The charge changes from zero to sin(k·x)/8. The raw current combines
a uniform drift, a transverse part e cos(k·x)/4 and a longitudinal
part 3k cos(k·x).

The expected current replaces 3k with k/|k|² and keeps the uniform
drift. For a = h²c²|k|²/4 the expected transverse electric factor is
(1 − a − h/4)/(1 + a). The independent check tests all components,
the two stored midpoint fields, Maxwell residuals, continuity,
Gauss's law and magnetic divergence. Removing the first component
of the corrected current must give the predicted Ampère error.
A nonzero mean charge change must register in both continuity and
Gauss's law. A nonfinite current must fail.

Both [CUDA.jl 6.4.1](sp199641.txt) and [6.6.0](sp1996.txt) passed
126 assertions outside MPI on an RTX PRO 4000 Blackwell, driver
596.36. Float32 and Float64 grid arrays use ComplexF64 cuFFT batches.
The acceptance bounds on this test are 2e−6 and 5e−13 respectively.
Use Julia 1.13.5 with the CUDA project resolving this source checkout.

    julia --startup-file=no --threads=1,0 -O1 --heap-size-hint=2G --check-bounds=yes --project="$project" test/device/cuda_spectral_maxwell.jl
