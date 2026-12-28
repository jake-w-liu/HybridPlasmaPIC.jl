# Charge, collision directions and radical rounding

A186 used the source at `fd7fff27`. Run each linked driver in a
separate Julia 1.13.5 process from the root of the tree under
test, using the test environment and the driver's absolute path.
The audit used `--startup-file=no --threads=1,0 -O1`, a 1 GB heap
hint, one BLAS thread and already compiled modules. The published
drivers look up package tests relative to the checkout root.

## Charge under flush to zero

One Float32 marker with weight half the smallest normal and
charge equal to the reciprocal of the smallest normal contributes
exactly 1/2. Float64 gives the same control. The previous reduction
lost stored subnormal weights with flushing enabled, accepting a
non-neutral periodic collection and rejecting a neutral one.

[The probe](inventory_pre.jl) failed [16 of 22 checks](inventory_pre.txt).
The flushing path now uses a dot product with one and the existing
exact accumulator, so subnormals are read from their bits. The
ordinary reduction is unchanged. [The new run](inventory_post.txt)
passed all 22 checks, 7,167 arithmetic assertions and 295 periodic
electrostatic tests with [inventory_post.jl](inventory_post.jl).
