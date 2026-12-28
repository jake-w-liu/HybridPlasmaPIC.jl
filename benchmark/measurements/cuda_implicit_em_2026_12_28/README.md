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

## Separated charge scales and spatial symmetries

On a nine-node line of length 2π, hold unit charges of opposite signs
at the first two nodes. Add h and −h at the next two nodes, with
h = 2⁻⁶⁵. The two moving charges have a represented rate of ±1.
The initial implementation transformed the opening and closing
densities separately. Their spectra rounded to the same values on
the Float32 control, giving nine zero current entries and a maximum
error of 0.3354159. Taking the difference at each node before the
transform recovers the signal. The test compares with a direct
four-term sine series at every node.

There is a second source of error on odd grids. A computed transform
of a spatial constant can contain small nonzero modes. In a uniform
drift this led to a spurious magnetic force and a rejected Float32
step. Handling a constant across the entire domain repaired that case.
PCS in two and three dimensions exposed a separate failure when a
field varied along only one axis. In the 5×3 Float64 case the gathered
magnetic component was −1.52×10⁻¹⁵⁸. Its squared rotation coefficient
was subnormal. Each packed component now records the axes along which
any line varies. The transform sets exactly forbidden coefficients to
zero. It also removes the parallel component directly on an axial mode.
No small-amplitude cutoff is used.

The [6.4.1](fields211641.txt) and [6.6.0](fields2116.txt) field tests
passed 132 assertions each, including the original 126.
