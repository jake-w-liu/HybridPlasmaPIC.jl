The baseline is 3ddb71b4. All commands use one Julia 1.13.5 thread, one BLAS
thread, bounds checks and -O1. Keep the strict (1.7,2.2) order interval and
both trajectory tolerances, 6e-5 and 1e-9 after amplitude normalization.
Record every failure. The earlier fixed-input experiments keep their original
results. A successful comparison with a discrete solution has no bearing on
the continuum threshold.

First compare the independent real-space line solution to the old plane
model on 8 and 256 cells at 128 steps. The exploratory 128-step sweep
covers CIC with 1 to 64 equally spaced midpoint strata per cell in powers
of two, TSC with 1 to 8 and PCS with 1 and 2. In the Float64 calculation,
TSC at 2 to 8 strata still missed the last position threshold.

For the physical study, use all six grids from 8 to 256. Cross 128
and 256 steps at fixed final time with P = 1, 2, 4 for TSC,
P = 1, 8, 32 for CIC, and P = 1 for PCS. Keep the stationary neutralizing
background, wave amplitude 1/16, length 8, maximal errors over all labels,
and public position and velocity arrays. Include both precisions and both
CUDA.jl versions. Use one device outside MPI. Record a timed synchronized
step after warmup. Count a sequence only when every adjacent order and
both observables pass.

Independently evaluate the smooth charge integral on the unbroken
Lagrangian sheet. Decompose endpoint errors at their actual maximizing
markers into signed contributions from time stepping, interpolation,
smoothed deposition, discrete sampling and particle feedback. Verify
reconstruction, quadrature refinement and local density limits at the
two zero-displacement nodes. Report these calculations separately.
